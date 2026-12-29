//! Prefix-cache, prompt checkpoint, namespace eviction (`#199`), and shared
//! fixed rules/tools prefix auto-snapshot (`#196`) helpers extracted from
//! `src/nemochonk/serve_adapter.zig`.

const std = @import("std");
const log = std.log.scoped(.nemochonk_serve);
const cuda = @import("cuda");
const l3_cache = @import("l3_cache");
const engine_mod = @import("engine.zig");
const mtp_mod = @import("mtp.zig");
const prefill_mod = @import("prefill.zig");
const session_store_mod = @import("session_store.zig");
const disk_cache_mod = @import("disk_cache.zig");
const serve_hooks = @import("serve_hooks.zig");
const serve_adapter_mod = @import("serve_adapter.zig");

const ServeAdapter = serve_adapter_mod.ServeAdapter;
const Error = serve_adapter_mod.Error;
const SessionEntry = session_store_mod.SessionEntry;
const GdpBlob = session_store_mod.GdpBlob;
const KvBlob = session_store_mod.KvBlob;
const EvictStats = session_store_mod.EvictStats;
const ProgressHook = serve_hooks.ProgressHook;

const dim = engine_mod.dim;
const gdp_conv_bytes = session_store_mod.gdp_conv_bytes;
const gdp_ssm_bytes = session_store_mod.gdp_ssm_bytes;

/// Minimum shared rules/tools prefix length in tokens before auto-snapshotting (`#196`).
pub const min_shared_prefix_tokens: u32 = 1000;

/// Tekken v15 control token IDs used to detect the fixed rules/tools prefix boundary (`#196`).
pub const TekkenPrefixIds = struct {
    bos_id: u32 = 1,
    settings_open_id: u32 = 36,
    settings_close_id: u32 = 37,
    sys_open_id: u32 = 17,
    sys_close_id: u32 = 18,
    tools_open_id: u32 = 5,
    tools_close_id: u32 = 6,
    inst_open_id: u32 = 3,
};

/// Result returned by `preparePrefixAndPrefill`.
pub const PrefillPrepResult = struct {
    cached_len: usize = 0,
    pstats: prefill_mod.PrefillStats = .{},
    cancelled: bool = false,
};

/// Parameters forwarded into `preparePrefixAndPrefill`.
pub const PrepareParams = struct {
    prompt_ids: []const u32,
    vis_query: l3_cache.VisionPrefixQuery,
    vis_override: ?prefill_mod.VisionOverride = null,
    image_token_id: u32 = 10,
    use_mtp: bool = false,
    compute_last_logits: bool = true,
    cancel_flag: ?*const std.atomic.Value(bool) = null,
    progress: ?ProgressHook = null,
    cache_ephemeral: bool = false,
    no_disk_cache: bool = false,
    kv_key_id: ?[]const u8 = null,
    shared_prefix_len: u32 = 0,
};

/// Scans a Tekken v15 prompt for its leading fixed rules/tools prefix:
/// optional `<s>`, optional `[MODEL_SETTINGS]..[/MODEL_SETTINGS]`, all leading
/// `[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]` blocks, and optional `[AVAILABLE_TOOLS]..[/AVAILABLE_TOOLS]`
/// right before the first conversation turn (`[INST]`). Returns `0` when no rules/tools exist (`#196`).
pub fn findTekkenSharedPrefixLen(prompt_ids: []const u32, ids: TekkenPrefixIds) usize {
    var pos: usize = 0;
    if (pos < prompt_ids.len and prompt_ids[pos] == ids.bos_id) {
        pos += 1;
    }
    if (pos < prompt_ids.len and prompt_ids[pos] == ids.settings_open_id) {
        const close_idx = std.mem.findScalarPos(u32, prompt_ids, pos + 1, ids.settings_close_id) orelse return 0;
        pos = close_idx + 1;
    }

    var saw_rules_or_tools = false;
    while (pos < prompt_ids.len and prompt_ids[pos] == ids.sys_open_id) {
        const close_idx = std.mem.findScalarPos(u32, prompt_ids, pos + 1, ids.sys_close_id) orelse break;
        pos = close_idx + 1;
        saw_rules_or_tools = true;
    }
    if (pos < prompt_ids.len and prompt_ids[pos] == ids.tools_open_id) {
        if (std.mem.findScalarPos(u32, prompt_ids, pos + 1, ids.tools_close_id)) |close_idx| {
            pos = close_idx + 1;
            saw_rules_or_tools = true;
        }
    }
    return if (saw_rules_or_tools) pos else 0;
}

/// Saves the `30.2 MiB` host-RAM GDP prompt checkpoint (plus optional `target_h`)
/// and records the owning namespace/pin metadata (`#129`, `#199`).
pub fn savePromptCheckpoint(self: *ServeAdapter, prompt_ids: []const u32, save_target_h: bool) Error!void {
    if (self.prompt_ckpt_conv == null) {
        self.prompt_ckpt_conv = try self.gpa.alloc(u8, gdp_conv_bytes);
    }
    if (self.prompt_ckpt_ssm == null) {
        self.prompt_ckpt_ssm = try self.gpa.alloc(u8, gdp_ssm_bytes);
    }
    try cuda.memory.copyDtoHAsync(self.prompt_ckpt_conv.?, self.eng.gdp_conv_state, self.eng.stream);
    try cuda.memory.copyDtoHAsync(self.prompt_ckpt_ssm.?, self.eng.gdp_ssm_state, self.eng.stream);
    if (save_target_h) {
        try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(&self.prompt_ckpt_target_h), self.eng.d_target_h, self.eng.stream);
    }
    try self.eng.stream.synchronize();
    self.prompt_ckpt_tokens.clearRetainingCapacity();
    try self.prompt_ckpt_tokens.appendSlice(self.gpa, prompt_ids);
    self.ckpt_vision_hash = self.cached_vision_hash;
    self.ckpt_namespace_hash = self.live_namespace_hash;
    self.ckpt_pinned = self.live_pinned;
    self.prompt_ckpt_has_target_h = save_target_h;
    self.has_prompt_ckpt = true;
}

/// Restores the host-RAM GDP prompt checkpoint onto `self.eng`.
pub fn restorePromptCheckpoint(self: *ServeAdapter) Error!void {
    try cuda.memory.copyHtoDAsync(self.eng.gdp_conv_state, self.prompt_ckpt_conv.?, self.eng.stream);
    try cuda.memory.copyHtoDAsync(self.eng.gdp_ssm_state, self.prompt_ckpt_ssm.?, self.eng.stream);
    try self.eng.stream.synchronize();
    self.last_target_h = self.prompt_ckpt_target_h;
    self.has_last_target_h = self.prompt_ckpt_has_target_h;
    self.cached_vision_hash = self.ckpt_vision_hash;
    self.live_namespace_hash = self.ckpt_namespace_hash;
    self.live_pinned = self.ckpt_pinned;
    self.cached_tokens.clearRetainingCapacity();
    try self.cached_tokens.appendSlice(self.gpa, self.prompt_ckpt_tokens.items);
}

/// Captures the live GPU branch (and shares its `KvBlob` with `prompt_ckpt` when shorter)
/// into `self.store` before switching away so alternating branches stay warm (`#129`).
pub fn archiveLiveBranch(self: *ServeAdapter) Error!void {
    return archiveLiveBranchInner(self, true);
}

/// Captures the live GPU branch (and shares its `KvBlob` with `prompt_ckpt` when shorter)
/// into host-RAM `self.store` ONLY — never touches `disk_cache` (`0` disk bytes for private threads, `#206`).
pub fn archiveLiveBranchRam(self: *ServeAdapter) Error!void {
    return archiveLiveBranchInner(self, false);
}

fn archiveLiveBranchInner(self: *ServeAdapter, write_disk: bool) Error!void {
    const live_len = self.cached_tokens.items.len;
    if (live_len == 0 or self.live_ephemeral) return;

    const kv_blob = try KvBlob.captureFromEngine(self.gpa, &self.eng, @intCast(live_len));
    defer kv_blob.release(self.gpa);

    const live_gdp = try GdpBlob.captureFromEngine(self.gpa, &self.eng, self.last_target_h, self.has_last_target_h);
    defer live_gdp.release(self.gpa);

    _ = try self.store.putAutoBranch(
        self.cached_tokens.items,
        self.cached_vision_hash,
        live_gdp,
        kv_blob,
        self.live_namespace_hash,
        self.live_pinned,
    );
    if (write_disk and !self.live_no_disk_cache) {
        if (self.disk_cache) |dc| if (live_len >= disk_cache_mod.default_min_persist_tokens) {
            _ = dc.saveForKey(self.cached_tokens.items, self.cached_vision_hash, self.live_namespace_hash, self.live_pinned, self.liveKvKeyId(), live_gdp, kv_blob) catch |err| log.warn("L3 archive save failed: {t}", .{err});
        };
    }

    // Also preserve `prompt_ckpt` sharing the exact same `kv_blob` (0 extra KV bytes, 0 extra DtoH!)
    // so follow-up turns that stripped reasoning_content still achieve a 100% prompt prefix hit.
    if (self.has_prompt_ckpt and
        self.prompt_ckpt_tokens.items.len > 0 and
        self.prompt_ckpt_tokens.items.len < live_len and
        self.ckpt_vision_hash == self.cached_vision_hash and
        self.prompt_ckpt_conv != null and
        self.prompt_ckpt_ssm != null)
    {
        const ckpt_gdp = try GdpBlob.createFromSlices(
            self.gpa,
            self.prompt_ckpt_conv.?,
            self.prompt_ckpt_ssm.?,
            self.prompt_ckpt_target_h,
            self.prompt_ckpt_has_target_h,
        );
        defer ckpt_gdp.release(self.gpa);

        _ = try self.store.putAutoBranch(
            self.prompt_ckpt_tokens.items,
            self.ckpt_vision_hash,
            ckpt_gdp,
            kv_blob,
            self.ckpt_namespace_hash,
            self.ckpt_pinned,
        );
        if (write_disk and !self.live_no_disk_cache) {
            if (self.disk_cache) |dc| if (self.prompt_ckpt_tokens.items.len >= disk_cache_mod.default_min_persist_tokens) {
                _ = dc.saveForKey(self.prompt_ckpt_tokens.items, self.ckpt_vision_hash, self.ckpt_namespace_hash, self.ckpt_pinned, self.liveKvKeyId(), ckpt_gdp, kv_blob) catch |err| log.warn("L3 ckpt save failed: {t}", .{err});
            };
        }
    }
}

/// Persists the live branch (and shorter `prompt_ckpt`) on `ServeAdapter.generate` exit:
/// - When `pin_ram and self.live_pinned`, captures `KvBlob` + `GdpBlob` once into `self.store`
///   even when `no_disk_cache == true` (`0` bytes written to disk for private threads).
/// - When `persist_disk` is also active, saves those exact same blobs to L3 NVMe (`0` duplicate GPU DtoH, `#206`).
pub fn persistOnExit(
    self: *ServeAdapter,
    pin_ram: bool,
    persist_disk: bool,
    progress: ?ProgressHook,
) void {
    const live_len = self.cached_tokens.items.len;
    if (self.live_ephemeral or live_len == 0) return;

    const want_ram = pin_ram and self.live_pinned;
    const want_disk = persist_disk and
        !self.live_no_disk_cache and
        self.disk_cache != null and
        live_len >= disk_cache_mod.default_min_persist_tokens;
    if (!want_ram and !want_disk) return;

    if (want_ram) {
        const n_save: u32 = @intCast(live_len);
        if (want_disk) if (progress) |p| p.onSave(0, n_save);

        const kv_blob = KvBlob.captureFromEngine(self.gpa, &self.eng, n_save) catch |err| {
            log.warn("persistOnExit KvBlob capture failed ({d} tok): {t}", .{ live_len, err });
            return;
        };
        defer kv_blob.release(self.gpa);

        const live_gdp = GdpBlob.captureFromEngine(self.gpa, &self.eng, self.last_target_h, self.has_last_target_h) catch |err| {
            log.warn("persistOnExit GdpBlob capture failed ({d} tok): {t}", .{ live_len, err });
            return;
        };
        defer live_gdp.release(self.gpa);

        _ = self.store.putAutoBranch(
            self.cached_tokens.items,
            self.cached_vision_hash,
            live_gdp,
            kv_blob,
            self.live_namespace_hash,
            true,
        ) catch |err| log.warn("persistOnExit putAutoBranch live failed: {t}", .{err});

        const kid = self.liveKvKeyId();
        if (want_disk) {
            if (self.disk_cache) |dc| {
                if (!dc.containsForKey(self.cached_tokens.items, self.cached_vision_hash, kid)) {
                    _ = dc.saveForKey(
                        self.cached_tokens.items,
                        self.cached_vision_hash,
                        self.live_namespace_hash,
                        true,
                        kid,
                        live_gdp,
                        kv_blob,
                    ) catch |err| log.warn("persistOnExit L3 save live failed ({d} tok): {t}", .{ live_len, err });
                }
            }
        }

        if (self.has_prompt_ckpt and
            self.prompt_ckpt_tokens.items.len > 0 and
            self.prompt_ckpt_tokens.items.len < live_len and
            self.ckpt_vision_hash == self.cached_vision_hash and
            self.prompt_ckpt_conv != null and
            self.prompt_ckpt_ssm != null)
        {
            if (GdpBlob.createFromSlices(
                self.gpa,
                self.prompt_ckpt_conv.?,
                self.prompt_ckpt_ssm.?,
                self.prompt_ckpt_target_h,
                self.prompt_ckpt_has_target_h,
            )) |ckpt_gdp| {
                defer ckpt_gdp.release(self.gpa);
                _ = self.store.putAutoBranch(
                    self.prompt_ckpt_tokens.items,
                    self.ckpt_vision_hash,
                    ckpt_gdp,
                    kv_blob,
                    self.ckpt_namespace_hash,
                    self.ckpt_pinned,
                ) catch |err| log.warn("persistOnExit putAutoBranch ckpt failed: {t}", .{err});

                if (want_disk and self.prompt_ckpt_tokens.items.len >= disk_cache_mod.default_min_persist_tokens) {
                    if (self.disk_cache) |dc| {
                        if (!dc.containsForKey(self.prompt_ckpt_tokens.items, self.ckpt_vision_hash, kid)) {
                            _ = dc.saveForKey(
                                self.prompt_ckpt_tokens.items,
                                self.ckpt_vision_hash,
                                self.ckpt_namespace_hash,
                                self.ckpt_pinned,
                                kid,
                                ckpt_gdp,
                                kv_blob,
                            ) catch |err| log.warn("persistOnExit L3 save ckpt failed ({d} tok): {t}", .{ self.prompt_ckpt_tokens.items.len, err });
                        }
                    }
                }
            } else |err| {
                log.warn("persistOnExit ckpt GdpBlob alloc failed: {t}", .{err});
            }
        }

        if (want_disk) if (progress) |p| p.onSave(n_save, n_save);
        return;
    }

    if (self.disk_cache) |dc| {
        const n_save: u32 = @intCast(live_len);
        if (progress) |p| p.onSave(0, n_save);
        dc.saveLiveAdapter(self);
        if (progress) |p| p.onSave(n_save, n_save);
    }
}

fn dropAllLiveState(self: *ServeAdapter) void {
    self.cached_tokens.clearRetainingCapacity();
    self.cached_vision_hash = 0;
    self.has_last_target_h = false;
    self.has_prompt_ckpt = false;
    self.ckpt_vision_hash = 0;
    self.ckpt_namespace_hash = 0;
    self.ckpt_pinned = false;
    self.live_namespace_hash = 0;
    self.live_ephemeral = false;
    self.live_pinned = false;
    self.live_no_disk_cache = false;
    self.live_kv_key_id_len = 0;
    if (self.dflash) |df| df.onBranchSwitch();
    self.eng.resetState() catch |err| log.warn("cancel recovery resetState failed: {t}", .{err});
}

fn recoverFromCancelledPrefill(self: *ServeAdapter, cached_len: usize) void {
    if (cached_len > 0 and
        self.has_prompt_ckpt and
        self.prompt_ckpt_conv != null and
        self.prompt_ckpt_ssm != null and
        self.prompt_ckpt_tokens.items.len <= cached_len)
    {
        restorePromptCheckpoint(self) catch |err| {
            log.warn("cancel recovery restorePromptCheckpoint failed: {t}", .{err});
            dropAllLiveState(self);
            return;
        };
        const restored_len: u32 = @intCast(self.prompt_ckpt_tokens.items.len);
        self.eng.kv_used_len = restored_len;
        self.eng.dsa_state.reset() catch |err| log.warn("cancel recovery dsa reset failed: {t}", .{err});
        if (self.dflash) |df| df.onPromptCkptRestore(restored_len);
        return;
    }
    dropAllLiveState(self);
}

/// Restores GPU state from a stored `SessionEntry`, skipping any `[0..lcp)` KV prefix
/// already bit-exact on GPU (`#129`).
pub fn restoreFromEntry(self: *ServeAdapter, entry: *const SessionEntry) Error!void {
    const gdp = entry.gdp orelse return error.CallbackFailed;
    const kv = entry.kv orelse return error.CallbackFailed;
    const range = session_store_mod.computeRestoreRange(
        self.cached_tokens.items,
        self.cached_vision_hash,
        entry.tokens,
        entry.vision_hash,
    );
    try self.eng.ensureKvCapacity(@intCast(entry.tokens.len));
    try kv.restoreToEngine(&self.eng, @intCast(entry.tokens.len), range.mqa_start, range.mtp_start);
    try gdp.restoreToEngine(&self.eng);

    self.last_target_h = gdp.target_h;
    self.has_last_target_h = gdp.has_target_h;
    self.cached_vision_hash = entry.vision_hash;
    self.cached_tokens.clearRetainingCapacity();
    try self.cached_tokens.appendSlice(self.gpa, entry.tokens);
    self.has_prompt_ckpt = false;
    self.ckpt_vision_hash = 0;
    self.ckpt_namespace_hash = 0;
    self.ckpt_pinned = false;
    self.live_namespace_hash = entry.namespace_hash;
    self.live_ephemeral = false;
    self.live_pinned = entry.pinned;
    if (self.dflash) |df| df.onBranchSwitch();
}

/// Evicts all RAM branches, the live GPU branch, and the host prompt checkpoint belonging
/// to `ns_hash` (`ns_hash == 0` is a no-op so shared rules are never touched, `#199`).
pub fn evictNamespace(self: *ServeAdapter, ns_hash: u64) EvictStats {
    if (ns_hash == 0) return .{};
    var ev = self.store.evictNamespace(ns_hash);

    var live_cleared_tokens: usize = 0;
    if (self.cached_tokens.items.len > 0 and self.live_namespace_hash == ns_hash) {
        live_cleared_tokens = self.cached_tokens.items.len;
        ev.tokens_freed += live_cleared_tokens;
        ev.entries_freed += 1;
        ev.bytes_freed += live_cleared_tokens * @sizeOf(u32);
        self.cached_tokens.clearRetainingCapacity();
        self.cached_vision_hash = 0;
        self.has_last_target_h = false;
        self.live_namespace_hash = 0;
        self.live_ephemeral = false;
        self.live_pinned = false;
        self.live_no_disk_cache = false;
        self.live_kv_key_id_len = 0;
        if (self.dflash) |df| df.onBranchSwitch();
        self.eng.resetState() catch |err| log.warn("evictNamespace resetState failed: {t}", .{err});
    }

    if (self.has_prompt_ckpt and self.ckpt_namespace_hash == ns_hash) {
        const ckpt_toks = self.prompt_ckpt_tokens.items.len;
        var ckpt_bytes: usize = ckpt_toks * @sizeOf(u32);
        if (self.prompt_ckpt_conv) |b| {
            ckpt_bytes += b.len;
            self.gpa.free(b);
            self.prompt_ckpt_conv = null;
        }
        if (self.prompt_ckpt_ssm) |b| {
            ckpt_bytes += b.len;
            self.gpa.free(b);
            self.prompt_ckpt_ssm = null;
        }
        ev.bytes_freed += ckpt_bytes;
        ev.entries_freed += 1;
        if (ckpt_toks > live_cleared_tokens) {
            ev.tokens_freed += ckpt_toks - live_cleared_tokens;
        }
        self.prompt_ckpt_tokens.clearRetainingCapacity();
        self.has_prompt_ckpt = false;
        self.ckpt_vision_hash = 0;
        self.ckpt_namespace_hash = 0;
        self.ckpt_pinned = false;
    }

    return ev;
}

const ProgressOffset = struct {
    hook: ProgressHook,
    base_done: u32,
    total: u32,

    fn onChunk(ctx: *anyopaque, done: u32, _: u32) void {
        const po: *const @This() = @ptrCast(@alignCast(ctx));
        po.hook.onPrefillChunkFn(po.hook.ctx, po.base_done + done, po.total);
    }
};

fn sliceVisionOverride(
    vis_override: ?prefill_mod.VisionOverride,
    start_k: usize,
    end_k: ?usize,
) ?prefill_mod.VisionOverride {
    const vo = vis_override orelse return null;
    if (start_k >= vo.embeds.len) return null;
    const stop = if (end_k) |ek| @min(ek, vo.embeds.len) else vo.embeds.len;
    if (stop <= start_k) return null;
    return .{
        .embeds = vo.embeds[start_k..stop],
        .image_token_id = vo.image_token_id,
    };
}

/// Resolves the longest matching prefix across live GPU state, host prompt checkpoint,
/// L2 `SessionStore`, and L3 NVMe `DiskCache`, then runs delta prefill (splitting cleanly
/// at `params.shared_prefix_len` to auto-snapshot shared rules/tools once, `#196`).
pub fn preparePrefixAndPrefill(self: *ServeAdapter, params: PrepareParams) Error!PrefillPrepResult {
    const prompt_ids = params.prompt_ids;
    const vis_query = params.vis_query;
    const req_vis_hash = vis_query.fullHash();
    const live_len = self.cached_tokens.items.len;
    const live_hit = vis_query.matchesEntry(prompt_ids, self.cached_tokens.items, self.cached_vision_hash);

    const ckpt_len = self.prompt_ckpt_tokens.items.len;
    const ckpt_hit = !live_hit and self.has_prompt_ckpt and
        vis_query.matchesEntry(prompt_ids, self.prompt_ckpt_tokens.items, self.ckpt_vision_hash);

    // Search multi-branch `SessionStore` (L2 RAM) or L3 NVMe `DiskCache` (`#129`, `#132`, `#193`).
    const cur_ram_len: usize = if (live_hit) live_len else if (ckpt_hit) ckpt_len else 0;
    var store_match_id: ?u64 = blk: {
        if (self.store.findBestPrefixWithQuery(prompt_ids, vis_query)) |best| {
            if (best.tokens.len > cur_ram_len) break :blk best.id;
        }
        break :blk null;
    };
    const best_ram_len: usize = if (store_match_id) |sid| blk: {
        for (self.store.entries.items) |*e| if (e.id == sid) break :blk e.tokens.len;
        break :blk cur_ram_len;
    } else cur_ram_len;
    var archived_for_disk = false;
    if (!params.no_disk_cache) {
        if (self.disk_cache) |dc| if (dc.findBestPrefixIndexWithQuery(prompt_ids, vis_query, params.kv_key_id)) |l3_idx| {
            const l3_toks: u32 = @intCast(dc.store.entries.items[l3_idx].tokens.len);
            if (l3_toks > best_ram_len) {
                if (params.progress) |p| p.onRestore(0, l3_toks);
                try archiveLiveBranch(self);
                archived_for_disk = true;
                store_match_id = try dc.promoteIntoStoreWithQuery(&self.store, prompt_ids, vis_query, params.kv_key_id);
            }
        };
    }

    var cached_len: usize = 0;

    if (live_hit or ckpt_hit or store_match_id != null) {
        if (store_match_id) |hit_id| {
            if (!archived_for_disk) try archiveLiveBranch(self);
            const hit_entry = blk: {
                for (self.store.entries.items) |*e| {
                    if (e.id == hit_id) break :blk e;
                }
                return error.CallbackFailed;
            };
            const rest_toks: u32 = @intCast(hit_entry.tokens.len);
            if (!archived_for_disk) if (params.progress) |p| p.onRestore(0, rest_toks);
            try restoreFromEntry(self, hit_entry);
            cached_len = self.cached_tokens.items.len;
            if (params.progress) |p| p.onRestore(@intCast(cached_len), @intCast(cached_len));
        } else if (ckpt_hit) {
            if (params.progress) |p| p.onRestore(0, @intCast(ckpt_len));
            if (live_len > ckpt_len) try archiveLiveBranch(self);
            try restorePromptCheckpoint(self);
            cached_len = ckpt_len;
            if (self.dflash) |df| df.onPromptCkptRestore(@intCast(ckpt_len));
            if (params.progress) |p| p.onRestore(@intCast(ckpt_len), @intCast(ckpt_len));
        } else {
            if (self.live_pinned and !self.live_ephemeral and !self.store.contains(self.cached_tokens.items, self.cached_vision_hash)) {
                try archiveLiveBranchRam(self);
            }
            cached_len = live_len;
            if (self.dflash) |df| df.onLivePrefixHit(@intCast(live_len));
        }

        const k_prefix = vis_query.countPrefixImageTokens(prompt_ids, cached_len) orelse 0;
        const suffix_vis = sliceVisionOverride(params.vis_override, k_prefix, null);
        const suffix = prompt_ids[cached_len..];
        if (params.progress) |p| p.onPrefillStartFn(p.ctx, @intCast(suffix.len), @intCast(cached_len));
        if (params.use_mtp and self.has_last_target_h) {
            @memcpy(self.eng.host_xfer[0 .. dim * 4], std.mem.sliceAsBytes(&self.last_target_h));
            try cuda.memory.copyHtoDAsync(self.eng.d_target_h, self.eng.host_xfer[0 .. dim * 4], self.eng.stream);
            const emb0_ov: ?*const [dim]f32 = if (suffix[0] == params.image_token_id)
                (if (suffix_vis) |sv| (if (sv.embeds.len > 0) &sv.embeds[0] else null) else null)
            else
                null;
            _ = try mtp_mod.mtpStepBatchWithEmbed(&self.eng, &.{suffix[0]}, emb0_ov, self.eng.d_target_h, @intCast(cached_len - 1), false);
        }
    } else {
        if (live_len > 0 or (self.has_prompt_ckpt and ckpt_len > 0)) {
            const live_diff = l3_cache.longestCommonPrefix(prompt_ids, self.cached_tokens.items);
            const ckpt_diff = if (self.has_prompt_ckpt) l3_cache.longestCommonPrefix(prompt_ids, self.prompt_ckpt_tokens.items) else 0;
            const got_live: i64 = if (live_diff < prompt_ids.len) @intCast(prompt_ids[live_diff]) else -1;
            const exp_live: i64 = if (live_diff < live_len) @intCast(self.cached_tokens.items[live_diff]) else -1;
            const got_ckpt: i64 = if (self.has_prompt_ckpt and ckpt_diff < prompt_ids.len) @intCast(prompt_ids[ckpt_diff]) else -1;
            const exp_ckpt: i64 = if (self.has_prompt_ckpt and ckpt_diff < ckpt_len) @intCast(self.prompt_ckpt_tokens.items[ckpt_diff]) else -1;
            log.debug(
                "prefix cache miss: prompt={d} live={d} ckpt={d} branches={d} vis_match={} | live_diff@{d} ({d} vs {d}) | ckpt_diff@{d} ({d} vs {d})",
                .{
                    prompt_ids.len,
                    live_len,
                    if (self.has_prompt_ckpt) ckpt_len else 0,
                    self.store.entries.items.len,
                    req_vis_hash == self.cached_vision_hash,
                    live_diff,
                    got_live,
                    exp_live,
                    ckpt_diff,
                    got_ckpt,
                    exp_ckpt,
                },
            );
        }
        try archiveLiveBranch(self);
        try self.eng.resetState();
        if (self.dflash) |df| df.onFreshPrefill();
        self.cached_tokens.clearRetainingCapacity();
        self.cached_vision_hash = req_vis_hash;
        self.ckpt_vision_hash = 0;
        self.ckpt_namespace_hash = 0;
        self.ckpt_pinned = false;
        self.has_last_target_h = false;
        self.has_prompt_ckpt = false;
        if (params.progress) |p| p.onPrefillStartFn(p.ctx, @intCast(prompt_ids.len), 0);
    }

    const s_len: usize = params.shared_prefix_len;
    const shared_vis_hash: ?u64 = if (!params.cache_ephemeral and
        s_len >= min_shared_prefix_tokens and
        s_len < prompt_ids.len and
        cached_len < s_len)
        vis_query.expectedHashForPrefix(prompt_ids, s_len)
    else
        null;

    const k_cached = if (cached_len > 0) (vis_query.countPrefixImageTokens(prompt_ids, cached_len) orelse 0) else 0;
    var pstats = prefill_mod.PrefillStats{};

    if (shared_vis_hash) |sv_hash| {
        const total_new: u32 = @intCast(prompt_ids.len - cached_len);
        const p1_len: u32 = @intCast(s_len - cached_len);
        const k_s = vis_query.countPrefixImageTokens(prompt_ids, s_len) orelse k_cached;
        const part1_vis = sliceVisionOverride(params.vis_override, k_cached, k_s);
        const part2_vis = sliceVisionOverride(params.vis_override, k_s, null);

        var po1: ProgressOffset = if (params.progress) |p| .{ .hook = p, .base_done = 0, .total = total_new } else undefined;
        const p1_stats = try prefill_mod.prefillBatched(&self.eng, prompt_ids[cached_len..s_len], @intCast(cached_len), .{
            .chunk_size = self.prefill_chunk,
            .populate_mtp = params.use_mtp,
            .compute_last_logits = false,
            .vision = part1_vis,
            .cancel_flag = params.cancel_flag,
            .onChunkFn = if (params.progress != null) ProgressOffset.onChunk else null,
            .on_chunk_ctx = if (params.progress != null) @ptrCast(&po1) else null,
            .dflash_taps = if (self.dflash) |df| df.prefillTapSink() else null,
        });
        if (p1_stats.cancelled) {
            recoverFromCancelledPrefill(self, cached_len);
            return .{ .cached_len = cached_len, .pstats = p1_stats, .cancelled = true };
        }

        // Snapshot shared rules/tools prefix at S (`namespace_hash = 0`, `shared_rules = true`, `#196`).
        const t_snap0 = std.Io.Clock.awake.now(self.io).nanoseconds;
        var shared_target_h: [dim]f32 = @splat(0.0);
        if (params.use_mtp) {
            try cuda.memory.copyDtoHAsync(std.mem.sliceAsBytes(&shared_target_h), self.eng.d_target_h, self.eng.stream);
            try self.eng.stream.synchronize();
        }
        const shared_kv = try KvBlob.captureFromEngine(self.gpa, &self.eng, @intCast(s_len));
        defer shared_kv.release(self.gpa);
        const shared_gdp = try GdpBlob.captureFromEngine(self.gpa, &self.eng, shared_target_h, params.use_mtp);
        defer shared_gdp.release(self.gpa);

        _ = try self.store.putSharedRules(prompt_ids[0..s_len], sv_hash, shared_gdp, shared_kv);
        if (!params.no_disk_cache) {
            if (self.disk_cache) |dc| {
                _ = dc.saveForKeyWithFlags(
                    prompt_ids[0..s_len],
                    sv_hash,
                    0,
                    false,
                    l3_cache.checkpoint_store.flag_shared_prefix,
                    params.kv_key_id,
                    shared_gdp,
                    shared_kv,
                ) catch |err| log.warn("L3 shared-prefix save failed ({d} tok): {t}", .{ s_len, err });
            }
        }
        const snap_ms = @as(f64, @floatFromInt(@max(@as(i96, 0), std.Io.Clock.awake.now(self.io).nanoseconds - t_snap0))) / 1e6;
        log.info("shared rules prefix snapshotted: {d} tokens in {d:.1} ms", .{ s_len, snap_ms });

        // Exact 1-token MTP bridge at `S - 1` so split prefill is bit-identical to unsplit.
        if (params.use_mtp) {
            const emb_s_ov: ?*const [dim]f32 = if (prompt_ids[s_len] == params.image_token_id)
                (if (part2_vis) |pv| (if (pv.embeds.len > 0) &pv.embeds[0] else null) else null)
            else
                null;
            _ = try mtp_mod.mtpStepBatchWithEmbed(&self.eng, &.{prompt_ids[s_len]}, emb_s_ov, self.eng.d_target_h, @intCast(s_len - 1), false);
        }

        var po2: ProgressOffset = if (params.progress) |p| .{ .hook = p, .base_done = p1_len, .total = total_new } else undefined;
        const p2_stats = try prefill_mod.prefillBatched(&self.eng, prompt_ids[s_len..], @intCast(s_len), .{
            .chunk_size = self.prefill_chunk,
            .populate_mtp = params.use_mtp,
            .compute_last_logits = params.compute_last_logits,
            .vision = part2_vis,
            .cancel_flag = params.cancel_flag,
            .onChunkFn = if (params.progress != null) ProgressOffset.onChunk else null,
            .on_chunk_ctx = if (params.progress != null) @ptrCast(&po2) else null,
            .dflash_taps = if (self.dflash) |df| df.prefillTapSink() else null,
        });
        pstats = p2_stats;
        pstats.hot_experts += p1_stats.hot_experts;
        pstats.cold_experts += p1_stats.cold_experts;
        pstats.tokens_processed += p1_stats.tokens_processed;
        pstats.chunks += p1_stats.chunks;

        if (p2_stats.cancelled) {
            recoverFromCancelledPrefill(self, cached_len);
            return .{ .cached_len = cached_len, .pstats = pstats, .cancelled = true };
        }
    } else {
        const suffix_vis = sliceVisionOverride(params.vis_override, k_cached, null);
        pstats = try prefill_mod.prefillBatched(&self.eng, prompt_ids[cached_len..], @intCast(cached_len), .{
            .chunk_size = self.prefill_chunk,
            .populate_mtp = params.use_mtp,
            .compute_last_logits = params.compute_last_logits,
            .vision = suffix_vis,
            .cancel_flag = params.cancel_flag,
            .onChunkFn = if (params.progress) |p| p.onPrefillChunkFn else null,
            .on_chunk_ctx = if (params.progress) |p| p.ctx else null,
            .dflash_taps = if (self.dflash) |df| df.prefillTapSink() else null,
        });
        if (pstats.cancelled) {
            recoverFromCancelledPrefill(self, cached_len);
            return .{ .cached_len = cached_len, .pstats = pstats, .cancelled = true };
        }
    }

    self.cached_vision_hash = req_vis_hash;
    try self.cached_tokens.appendSlice(self.gpa, prompt_ids[cached_len..]);
    self.cum_hot += pstats.hot_experts;
    self.cum_cold += pstats.cold_experts;
    return .{ .cached_len = cached_len, .pstats = pstats, .cancelled = false };
}

test "findTekkenSharedPrefixLen detects [MODEL_SETTINGS] + [SYSTEM_PROMPT] + [AVAILABLE_TOOLS] boundary (#196)" {
    const ids: TekkenPrefixIds = .{};

    // Full header: <s> [MODEL_SETTINGS] .. [/MODEL_SETTINGS] [SYSTEM_PROMPT] .. [/SYSTEM_PROMPT] [AVAILABLE_TOOLS] .. [/AVAILABLE_TOOLS] [INST] .. [/INST]
    const full = [_]u32{ 1, 36, 100, 101, 37, 17, 200, 201, 18, 5, 300, 301, 6, 3, 400, 4 };
    try std.testing.expectEqual(@as(usize, 13), findTekkenSharedPrefixLen(&full, ids));

    // Multiple leading [SYSTEM_PROMPT] blocks + tools.
    const multi_sys = [_]u32{ 1, 17, 200, 18, 17, 201, 202, 18, 5, 300, 6, 3, 400, 4 };
    try std.testing.expectEqual(@as(usize, 11), findTekkenSharedPrefixLen(&multi_sys, ids));

    // System only (no tools).
    const sys_only = [_]u32{ 1, 36, 100, 37, 17, 200, 201, 18, 3, 400, 4 };
    try std.testing.expectEqual(@as(usize, 8), findTekkenSharedPrefixLen(&sys_only, ids));

    // Tools only (no system).
    const tools_only = [_]u32{ 1, 36, 100, 37, 5, 300, 301, 6, 3, 400, 4 };
    try std.testing.expectEqual(@as(usize, 8), findTekkenSharedPrefixLen(&tools_only, ids));

    // No BOS.
    const no_bos = [_]u32{ 17, 200, 18, 3, 400, 4 };
    try std.testing.expectEqual(@as(usize, 3), findTekkenSharedPrefixLen(&no_bos, ids));

    // Settings + user only (no rules/tools) -> 0.
    const no_rules = [_]u32{ 1, 36, 100, 37, 3, 400, 4 };
    try std.testing.expectEqual(@as(usize, 0), findTekkenSharedPrefixLen(&no_rules, ids));

    // Unclosed settings / unclosed system / empty -> 0.
    const unclosed_settings = [_]u32{ 1, 36, 100, 17, 200, 18, 3, 400, 4 };
    try std.testing.expectEqual(@as(usize, 0), findTekkenSharedPrefixLen(&unclosed_settings, ids));
    const unclosed_sys = [_]u32{ 1, 17, 200, 201 };
    try std.testing.expectEqual(@as(usize, 0), findTekkenSharedPrefixLen(&unclosed_sys, ids));
    try std.testing.expectEqual(@as(usize, 0), findTekkenSharedPrefixLen(&.{}, ids));
}
