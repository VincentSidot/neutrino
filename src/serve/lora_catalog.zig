//! Cached Image LoRA catalog, metadata/thumbnail extractor, and early pre-GPU validator (`#176`).
//!
//! Serves:
//! - `GET /v1/images/loras[?model=<id>]`
//! - `GET /v1/images/loras/<id>/thumbnail`
//!
//! Reads only Safetensors JSON headers (`0` tensor reads, `0` VRAM) and caches parsed entries
//! keyed by `(mtime_ns, file_size)` of both the `.safetensors` file and optional `<stem>.json`
//! sidecar so warm listing of 45+ LoRAs completes in `< 5 ms`.

const std = @import("std");
const weights = @import("weights");
const image_gen = @import("image_gen");
const openai = @import("openai.zig");
const transport = @import("http_transport.zig");
const media_store_mod = @import("media_store.zig");

const Allocator = std.mem.Allocator;

/// Maximum Safetensors JSON header read while scanning LoRA metadata (`16 MiB`).
const max_header_bytes: usize = 16 << 20;
/// Maximum number of triggers extracted per LoRA (`#176`).
pub const max_triggers: usize = 8;

/// Recommended LoRA strength range advertised in `GET /v1/images/loras`.
pub const StrengthRange = struct {
    default: f32 = 1.0,
    min: f32 = 0.0,
    max: f32 = 1.5,
};

/// Provenance of a LoRA's suggested `steps`/`guidance` (`#187`).
pub const SuggestSource = enum {
    metadata,
    note,
    name,

    /// Wire label emitted in `GET /v1/images/loras`.
    pub fn asStr(self: SuggestSource) []const u8 {
        return switch (self) {
            .metadata => "metadata",
            .note => "note",
            .name => "name",
        };
    }
};

/// Optional sampling hints reported by a LoRA (`metadata` > `note` > `name` guess, `#187`).
/// Purely informational: neutrino never auto-applies `suggests`.
pub const Suggests = struct {
    steps: ?u32 = null,
    guidance: ?f32 = null,
    from: SuggestSource,
};

/// Cached metadata entry for one `.safetensors` LoRA file under `image_loras_dir`.
pub const Entry = struct {
    id: []u8,
    abs_path: []u8,
    title: []u8,
    trained_as: ?[]u8 = null,
    trained_on: ?[]u8 = null,
    note: ?[]u8 = null,
    triggers: [][]u8,
    strength: StrengthRange = .{},
    suggests: ?Suggests = null,
    rank: u32 = 0,
    size_mib: u64 = 0,
    vram_mib: u64 = 0,
    compatible_qwen21: bool = false,
    compatible_ideogram46: bool = false,
    is_lokr: bool = false,
    has_thumbnail: bool = false,
    mismatch_reason: []u8,

    // Cache invalidation keys.
    file_size: u64 = 0,
    file_mtime_ns: i96 = 0,
    sidecar_size: u64 = 0,
    sidecar_mtime_ns: i96 = 0,
    has_sidecar: bool = false,

    /// Frees all owned heap allocations for this entry.
    pub fn deinit(self: *Entry, gpa: Allocator) void {
        gpa.free(self.id);
        gpa.free(self.abs_path);
        gpa.free(self.title);
        if (self.trained_as) |t| gpa.free(t);
        if (self.trained_on) |t| gpa.free(t);
        if (self.note) |n| gpa.free(n);
        for (self.triggers) |tr| gpa.free(tr);
        gpa.free(self.triggers);
        gpa.free(self.mismatch_reason);
        self.* = undefined;
    }

    /// Returns `true` when this adapter matches the given backend `family` string (`#186`).
    pub fn isCompatibleWithFamily(self: *const Entry, family: []const u8) bool {
        if (std.ascii.eqlIgnoreCase(family, "Qwen-Image-2.1")) return self.compatible_qwen21;
        if (std.ascii.eqlIgnoreCase(family, "Ideogram-4.6")) return self.compatible_ideogram46;
        return false;
    }
};

/// Thread-safe `(mtime, size)`-validated LoRA metadata cache (`#176`).
pub const LoraCatalog = struct {
    mu: std.Io.Mutex = .init,
    entries: std.StringHashMapUnmanaged(Entry) = .empty,
    /// Monotonic count of header parses performed (useful for unit tests proving cache hits).
    parse_count: std.atomic.Value(u64) = .init(0),

    /// Releases all cached entries.
    pub fn deinit(self: *LoraCatalog, gpa: Allocator) void {
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            kv.value_ptr.deinit(gpa);
        }
        self.entries.deinit(gpa);
        self.* = .{};
    }

    /// Snapshot returned by `inspectByPath` (`#176`, `#186`).
    pub const InspectResult = struct {
        compatible_qwen21: bool,
        compatible_ideogram46: bool,
        reason_len: usize,

        /// Returns `true` when the inspected adapter matches `family` (`"Qwen-Image-2.1"` or `"Ideogram-4.6"`).
        pub fn isCompatible(self: InspectResult, family: []const u8) bool {
            if (std.ascii.eqlIgnoreCase(family, "Qwen-Image-2.1")) return self.compatible_qwen21;
            if (std.ascii.eqlIgnoreCase(family, "Ideogram-4.6")) return self.compatible_ideogram46;
            return false;
        }
    };

    /// Ensures the cache entry for `(id, abs_path)` is up to date and returns a snapshot of its
    /// compatibility + mismatch reason (`0` tensor reads when warm).
    pub fn inspectByPath(
        self: *LoraCatalog,
        gpa: Allocator,
        io: std.Io,
        id: []const u8,
        abs_path: []const u8,
        reason_buf: *[160]u8,
    ) Allocator.Error!InspectResult {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        const entry = try self.getOrRefreshLocked(gpa, io, id, abs_path);
        const n = @min(entry.mismatch_reason.len, reason_buf.len);
        @memcpy(reason_buf[0..n], entry.mismatch_reason[0..n]);
        return .{
            .compatible_qwen21 = entry.compatible_qwen21,
            .compatible_ideogram46 = entry.compatible_ideogram46,
            .reason_len = n,
        };
    }

    /// Formats `GET /v1/images/loras[?model=<id>]` JSON directly from the warm cache (`#176`).
    pub fn renderListJson(
        self: *LoraCatalog,
        gpa: Allocator,
        io: std.Io,
        loras_dir: ?[]const u8,
        backends: []const image_gen.ImageGenBackend,
        filter_model: ?[]const u8,
    ) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try out.appendSlice(gpa, "{\"loras\":[");

        const dir_path = loras_dir orelse {
            try out.appendSlice(gpa, "]}\n");
            return try out.toOwnedSlice(gpa);
        };

        var files: std.ArrayList(FoundFile) = .empty;
        defer {
            for (files.items) |f| {
                gpa.free(f.id);
                gpa.free(f.abs_path);
            }
            files.deinit(gpa);
        }
        collectLoraFiles(gpa, io, dir_path, "", &files, 0);
        std.mem.sort(FoundFile, files.items, {}, struct {
            fn lt(_: void, a: FoundFile, b: FoundFile) bool {
                return std.mem.lessThan(u8, a.id, b.id);
            }
        }.lt);

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);

        var written: usize = 0;
        for (files.items) |f| {
            const entry = try self.getOrRefreshLocked(gpa, io, f.id, f.abs_path);

            // Compute compatible loaded models for this entry.
            var compat_models: [8][]const u8 = undefined;
            var n_compat: usize = 0;
            for (backends) |b| {
                if (b.meta.supports_lora and entry.isCompatibleWithFamily(b.meta.family) and n_compat < compat_models.len) {
                    compat_models[n_compat] = b.model_name;
                    n_compat += 1;
                }
            }
            if (filter_model) |fm| {
                if (fm.len > 0) {
                    var matched = false;
                    for (compat_models[0..n_compat]) |cm| {
                        if (std.ascii.eqlIgnoreCase(cm, fm) or startsWithIgnoreCase(cm, fm)) {
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) continue;
                }
            }

            if (written > 0) try out.append(gpa, ',');
            written += 1;
            try appendEntryJson(gpa, &out, entry, compat_models[0..n_compat]);
        }

        try out.appendSlice(gpa, "]}\n");
        return try out.toOwnedSlice(gpa);
    }

    fn getOrRefreshLocked(
        self: *LoraCatalog,
        gpa: Allocator,
        io: std.Io,
        id: []const u8,
        abs_path: []const u8,
    ) Allocator.Error!*const Entry {
        const st = statFile(io, abs_path);
        const sidecar_path = try sidecarJsonPath(gpa, abs_path);
        defer gpa.free(sidecar_path);
        const sst = statFile(io, sidecar_path);

        if (self.entries.getPtr(id)) |existing| {
            if (existing.file_size == st.size and
                existing.file_mtime_ns == st.mtime_ns and
                existing.has_sidecar == sst.exists and
                existing.sidecar_size == sst.size and
                existing.sidecar_mtime_ns == sst.mtime_ns)
            {
                return existing;
            }
            var fresh = try parseLoraEntry(gpa, io, id, abs_path, st, sidecar_path, sst);
            errdefer fresh.deinit(gpa);
            _ = self.parse_count.fetchAdd(1, .monotonic);
            if (self.entries.fetchRemove(id)) |removed| {
                var old = removed.value;
                old.deinit(gpa);
            }
            try self.entries.put(gpa, fresh.id, fresh);
            return self.entries.getPtr(fresh.id).?;
        }

        var fresh = try parseLoraEntry(gpa, io, id, abs_path, st, sidecar_path, sst);
        errdefer fresh.deinit(gpa);
        _ = self.parse_count.fetchAdd(1, .monotonic);
        try self.entries.put(gpa, fresh.id, fresh);
        return self.entries.getPtr(fresh.id).?;
    }
};

const FileStat = struct {
    exists: bool = false,
    size: u64 = 0,
    mtime_ns: i96 = 0,
};

fn statFile(io: std.Io, path: []const u8) FileStat {
    const f = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return .{};
    defer f.close(io);
    const st = f.stat(io) catch return .{};
    return .{
        .exists = true,
        .size = st.size,
        .mtime_ns = st.mtime.nanoseconds,
    };
}

const FoundFile = struct {
    id: []u8,
    abs_path: []u8,
};

fn collectLoraFiles(
    gpa: Allocator,
    io: std.Io,
    dir_path: []const u8,
    rel_prefix: []const u8,
    out: *std.ArrayList(FoundFile),
    depth: u32,
) void {
    if (depth > 4) return;
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return;
    defer dir.close(io);

    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.name.len == 0 or entry.name[0] == '.') continue;
        if (entry.kind == .directory) {
            const sub_dir = std.Io.Dir.path.join(gpa, &.{ dir_path, entry.name }) catch continue;
            defer gpa.free(sub_dir);
            const sub_rel = if (rel_prefix.len == 0)
                gpa.dupe(u8, entry.name) catch continue
            else
                gpa.print("{s}/{s}", .{ rel_prefix, entry.name }) catch continue;
            defer gpa.free(sub_rel);
            collectLoraFiles(gpa, io, sub_dir, sub_rel, out, depth + 1);
        } else if (entry.kind == .file or entry.kind == .sym_link) {
            if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
            const stem = entry.name[0 .. entry.name.len - ".safetensors".len];
            const id = if (rel_prefix.len == 0)
                gpa.dupe(u8, stem) catch continue
            else
                gpa.print("{s}/{s}", .{ rel_prefix, stem }) catch continue;
            errdefer gpa.free(id);
            const abs_path = std.Io.Dir.path.join(gpa, &.{ dir_path, entry.name }) catch {
                gpa.free(id);
                continue;
            };
            out.append(gpa, .{ .id = id, .abs_path = abs_path }) catch {
                gpa.free(id);
                gpa.free(abs_path);
                continue;
            };
        }
    }
}

fn sidecarJsonPath(gpa: Allocator, safetensors_path: []const u8) Allocator.Error![]u8 {
    const stem = if (std.mem.endsWith(u8, safetensors_path, ".safetensors"))
        safetensors_path[0 .. safetensors_path.len - ".safetensors".len]
    else
        safetensors_path;
    return try gpa.print("{s}.json", .{stem});
}

fn findSidecarThumbPath(gpa: Allocator, io: std.Io, safetensors_path: []const u8) Allocator.Error!?struct { path: []u8, mime: []const u8 } {
    const stem = if (std.mem.endsWith(u8, safetensors_path, ".safetensors"))
        safetensors_path[0 .. safetensors_path.len - ".safetensors".len]
    else
        safetensors_path;
    const exts = [_]struct { ext: []const u8, mime: []const u8 }{
        .{ .ext = ".png", .mime = "image/png" },
        .{ .ext = ".jpg", .mime = "image/jpeg" },
        .{ .ext = ".jpeg", .mime = "image/jpeg" },
        .{ .ext = ".webp", .mime = "image/webp" },
    };
    for (exts) |e| {
        const cand = try gpa.print("{s}{s}", .{ stem, e.ext });
        if (statFile(io, cand).exists) {
            return .{ .path = cand, .mime = e.mime };
        }
        gpa.free(cand);
    }
    return null;
}

/// Reads only the Safetensors JSON header bytes (`0` tensor reads). Returns `null` on broken files.
fn readSafetensorsHeaderJson(gpa: Allocator, io: std.Io, abs_path: []const u8) Allocator.Error!?[]u8 {
    const f = std.Io.Dir.cwd().openFile(io, abs_path, .{ .mode = .read_only }) catch return null;
    defer f.close(io);
    var len_buf: [8]u8 = undefined;
    const n_len = f.readPositionalAll(io, &len_buf, 0) catch return null;
    if (n_len < 8) return null;
    const hdr_len = std.mem.readInt(u64, &len_buf, .little);
    if (hdr_len == 0 or hdr_len > max_header_bytes) return null;
    const out = try gpa.alloc(u8, @intCast(hdr_len));
    errdefer gpa.free(out);
    const got = f.readPositionalAll(io, out, 8) catch {
        gpa.free(out);
        return null;
    };
    if (got < out.len) {
        gpa.free(out);
        return null;
    }
    return out;
}

fn parseLoraEntry(
    gpa: Allocator,
    io: std.Io,
    id: []const u8,
    abs_path: []const u8,
    st: FileStat,
    sidecar_path: []const u8,
    sst: FileStat,
) Allocator.Error!Entry {
    const id_copy = try gpa.dupe(u8, id);
    errdefer gpa.free(id_copy);
    const path_copy = try gpa.dupe(u8, abs_path);
    errdefer gpa.free(path_copy);

    const slash = std.mem.findScalarLast(u8, id, '/');
    const basename = if (slash) |s| id[s + 1 ..] else id;

    var title: []u8 = try gpa.dupe(u8, basename);
    errdefer gpa.free(title);
    var trained_as: ?[]u8 = null;
    errdefer if (trained_as) |t| gpa.free(t);
    var trained_on: ?[]u8 = null;
    errdefer if (trained_on) |t| gpa.free(t);
    var note: ?[]u8 = null;
    errdefer if (note) |n| gpa.free(n);
    var triggers: std.ArrayList([]u8) = .empty;
    errdefer {
        for (triggers.items) |tr| gpa.free(tr);
        triggers.deinit(gpa);
    }
    var strength: StrengthRange = .{};
    var meta_suggests: ?Suggests = null;
    var has_header_thumb = false;

    // 1. Inspect tensor compatibility + rank + VRAM via existing `ParsedPlan` (`0` tensor reads).
    var summary: image_gen.lora.HeaderSummary = .{};
    if (weights.safetensors.SafetensorsFile.open(gpa, io, abs_path)) |sf_val| {
        var sf = sf_val;
        defer sf.deinit();
        summary = image_gen.lora.inspectSafetensorsHeader(&sf);
    } else |_| {
        const msg = std.mem.print(&summary.mismatch_reason_buf, "unreadable or corrupted safetensors header", .{}) catch "invalid header";
        summary.mismatch_reason_len = msg.len;
    }

    // 2. Parse optional `__metadata__` from the JSON header.
    if (try readSafetensorsHeaderJson(gpa, io, abs_path)) |hdr_json| {
        defer gpa.free(hdr_json);
        if (std.json.parseFromSlice(std.json.Value, gpa, hdr_json, .{}) catch null) |parsed| {
            defer parsed.deinit();
            if (parsed.value == .object) {
                if (parsed.value.object.get("__metadata__")) |mv| {
                    if (mv == .object) {
                        const meta = mv.object;
                        // Keep training metadata in `trained_as` only — never override user filename `title` (#184).
                        if (getNonEmptyStr(meta, "modelspec.title") orelse getNonEmptyStr(meta, "ss_output_name")) |t_str| {
                            trained_as = try gpa.dupe(u8, t_str);
                        }
                        if (getNonEmptyStr(meta, "modelspec.architecture") orelse
                            getNonEmptyStr(meta, "ss_base_model_version") orelse
                            getNonEmptyStr(meta, "base_model") orelse
                            getNonEmptyStr(meta, "ss_architecture")) |tr_on|
                        {
                            trained_on = try gpa.dupe(u8, tr_on);
                        }
                        if (getNonEmptyStr(meta, "modelspec.thumbnail")) |th| {
                            if (std.mem.startsWith(u8, th, "data:image/")) has_header_thumb = true;
                        }
                        if (getNonEmptyStr(meta, "modelspec.trigger_phrase")) |tp| {
                            try parseTriggerPhrase(gpa, tp, &triggers);
                        } else if (getNonEmptyStr(meta, "ss_tag_frequency")) |tf_json| {
                            try parseTagFrequency(gpa, tf_json, &triggers);
                        }
                        if (summary.rank == 0) {
                            if (getNonEmptyStr(meta, "ss_network_dim")) |dim_s| {
                                if (std.fmt.parseInt(u32, dim_s, 10) catch null) |d| {
                                    if (d > 0 and d <= 4096) summary.rank = d;
                                }
                            }
                        }
                        meta_suggests = extractSuggestsFromMetadata(meta);
                    }
                }
            }
        }
    }

    // 3. Apply optional sidecar `<stem>.json` overrides (wins over header, `#176`).
    if (sst.exists and sst.size > 0 and sst.size <= (1 << 20)) {
        if (std.Io.Dir.cwd().readFileAlloc(io, sidecar_path, gpa, .limited(1 << 20)) catch null) |sc_bytes| {
            defer gpa.free(sc_bytes);
            if (std.json.parseFromSlice(std.json.Value, gpa, sc_bytes, .{}) catch null) |sc_parsed| {
                defer sc_parsed.deinit();
                if (sc_parsed.value == .object) {
                    const obj = sc_parsed.value.object;
                    if (getNonEmptyStr(obj, "title")) |t_str| {
                        gpa.free(title);
                        title = try gpa.dupe(u8, t_str);
                    }
                    if (obj.get("note")) |nv| {
                        if (nv == .string) {
                            if (note) |old_n| gpa.free(old_n);
                            note = try gpa.dupe(u8, nv.string);
                        } else if (nv == .null) {
                            if (note) |old_n| gpa.free(old_n);
                            note = null;
                        }
                    }
                    if (obj.get("triggers")) |tv| {
                        if (tv == .array) {
                            for (triggers.items) |tr| gpa.free(tr);
                            triggers.clearRetainingCapacity();
                            for (tv.array.items) |item| {
                                if (triggers.items.len >= max_triggers) break;
                                if (item == .string) {
                                    const tr = std.mem.trim(u8, item.string, " \t\r\n");
                                    if (tr.len > 0) try triggers.append(gpa, try gpa.dupe(u8, tr));
                                }
                            }
                        }
                    }
                    if (obj.get("strength")) |sv| {
                        if (sv == .object) {
                            if (parseOptF32(sv.object.get("default"))) |v| strength.default = v;
                            if (parseOptF32(sv.object.get("min"))) |v| strength.min = v;
                            if (parseOptF32(sv.object.get("max"))) |v| strength.max = v;
                        }
                    }
                    if (extractSuggestsFromSidecar(obj)) |sc_sug| {
                        meta_suggests = sc_sug;
                    }
                }
            }
        }
    }

    const suggests: ?Suggests = meta_suggests orelse
        (if (note) |n| extractSuggestsFromNote(n) else null) orelse
        extractSuggestsFromName(basename);

    var has_thumb = has_header_thumb;
    if (!has_thumb) {
        if (try findSidecarThumbPath(gpa, io, abs_path)) |sc_th| {
            gpa.free(sc_th.path);
            has_thumb = true;
        }
    }

    // Only keep `trained_as` when it differs from the final `title` (`#184`).
    if (trained_as) |ta| {
        if (std.mem.eql(u8, ta, title)) {
            gpa.free(ta);
            trained_as = null;
        }
    }

    const reason_copy = try gpa.dupe(u8, summary.mismatchReason());
    errdefer gpa.free(reason_copy);
    const trig_slice = try triggers.toOwnedSlice(gpa);

    const size_mib: u64 = if (st.size == 0) 0 else @max(@as(u64, 1), (st.size + (1 << 20) - 1) >> 20);
    const vram_mib: u64 = if (!summary.compatible or summary.vram_bytes == 0) 0 else @max(@as(u64, 1), (summary.vram_bytes + (1 << 20) - 1) >> 20);

    return .{
        .id = id_copy,
        .abs_path = path_copy,
        .title = title,
        .trained_as = trained_as,
        .trained_on = trained_on,
        .note = note,
        .triggers = trig_slice,
        .strength = strength,
        .suggests = suggests,
        .rank = summary.rank,
        .size_mib = size_mib,
        .vram_mib = vram_mib,
        .compatible_qwen21 = summary.compatible_qwen21,
        .compatible_ideogram46 = summary.compatible_ideogram46,
        .is_lokr = summary.is_lokr,
        .has_thumbnail = has_thumb,
        .mismatch_reason = reason_copy,
        .file_size = st.size,
        .file_mtime_ns = st.mtime_ns,
        .sidecar_size = sst.size,
        .sidecar_mtime_ns = sst.mtime_ns,
        .has_sidecar = sst.exists,
    };
}

fn getNonEmptyStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    if (v != .string) return null;
    const trimmed = std.mem.trim(u8, v.string, " \t\r\n");
    return if (trimmed.len > 0) trimmed else null;
}

fn parseOptF32(opt_v: ?std.json.Value) ?f32 {
    const v = opt_v orelse return null;
    const f: f32 = switch (v) {
        .float => |fl| @floatCast(fl),
        .integer => |n| @floatFromInt(n),
        else => return null,
    };
    return if (std.math.isFinite(f)) f else null;
}

fn parseTriggerPhrase(gpa: Allocator, raw: []const u8, out: *std.ArrayList([]u8)) Allocator.Error!void {
    var it = std.mem.tokenizeAny(u8, raw, ",\n;");
    while (it.next()) |tok| {
        if (out.items.len >= max_triggers) break;
        const trimmed = std.mem.trim(u8, tok, " \t\r\n");
        if (trimmed.len == 0) continue;
        try out.append(gpa, try gpa.dupe(u8, trimmed));
    }
}

const TagCount = struct {
    tag: []const u8,
    count: u64,
};

fn parseTagFrequency(gpa: Allocator, raw_json: []const u8, out: *std.ArrayList([]u8)) Allocator.Error!void {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, raw_json, .{}) catch return;
    defer parsed.deinit();
    if (parsed.value != .object) return;

    var counts: std.StringHashMapUnmanaged(u64) = .empty;
    defer counts.deinit(gpa);

    var outer_it = parsed.value.object.iterator();
    while (outer_it.next()) |bucket| {
        if (bucket.value_ptr.* != .object) continue;
        var inner_it = bucket.value_ptr.object.iterator();
        while (inner_it.next()) |kv| {
            const tag = std.mem.trim(u8, kv.key_ptr.*, " \t\r\n");
            if (tag.len == 0) continue;
            const c: u64 = switch (kv.value_ptr.*) {
                .integer => |n| if (n > 0) @intCast(n) else 0,
                .float => |f| if (f > 0) @intFromFloat(f) else 0,
                else => 0,
            };
            if (c == 0) continue;
            const gop = try counts.getOrPut(gpa, tag);
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += c;
        }
    }

    var sorted: std.ArrayList(TagCount) = .empty;
    defer sorted.deinit(gpa);
    var cit = counts.iterator();
    while (cit.next()) |kv| {
        try sorted.append(gpa, .{ .tag = kv.key_ptr.*, .count = kv.value_ptr.* });
    }
    std.mem.sort(TagCount, sorted.items, {}, struct {
        fn gt(_: void, a: TagCount, b: TagCount) bool {
            if (a.count != b.count) return a.count > b.count;
            return std.mem.lessThan(u8, a.tag, b.tag);
        }
    }.gt);

    for (sorted.items[0..@min(sorted.items.len, max_triggers)]) |tc| {
        try out.append(gpa, try gpa.dupe(u8, tc.tag));
    }
}

fn appendEntryJson(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    e: *const Entry,
    compat_models: []const []const u8,
) Allocator.Error!void {
    try out.appendSlice(gpa, "{\"id\":");
    try openai.appendJsonString(gpa, out, e.id);
    try out.appendSlice(gpa, ",\"title\":");
    try openai.appendJsonString(gpa, out, e.title);
    try out.appendSlice(gpa, ",\"file\":");
    try openai.appendJsonString(gpa, out, e.abs_path);
    if (e.trained_as) |ta| {
        try out.appendSlice(gpa, ",\"trained_as\":");
        try openai.appendJsonString(gpa, out, ta);
    }
    try out.appendSlice(gpa, ",\"models\":[");
    for (compat_models, 0..) |m, i| {
        if (i > 0) try out.append(gpa, ',');
        try openai.appendJsonString(gpa, out, m);
    }
    try out.appendSlice(gpa, "],\"trained_on\":");
    if (e.trained_on) |t| {
        try openai.appendJsonString(gpa, out, t);
    } else {
        try out.appendSlice(gpa, "null");
    }
    try out.print(
        gpa,
        ",\"rank\":{d},\"size_mib\":{d},\"vram_mib\":{d},\"triggers\":[",
        .{ e.rank, e.size_mib, e.vram_mib },
    );
    for (e.triggers, 0..) |tr, i| {
        if (i > 0) try out.append(gpa, ',');
        try openai.appendJsonString(gpa, out, tr);
    }
    try out.print(
        gpa,
        "],\"strength\":{{\"default\":{d:.2},\"min\":{d:.2},\"max\":{d:.2}}},\"thumbnail\":{},\"note\":",
        .{ e.strength.default, e.strength.min, e.strength.max, e.has_thumbnail },
    );
    if (e.note) |n| {
        try openai.appendJsonString(gpa, out, n);
    } else {
        try out.appendSlice(gpa, "null");
    }
    if (e.suggests) |sug| {
        try out.appendSlice(gpa, ",\"suggests\":{\"steps\":");
        if (sug.steps) |s| try out.print(gpa, "{d}", .{s}) else try out.appendSlice(gpa, "null");
        try out.appendSlice(gpa, ",\"guidance\":");
        if (sug.guidance) |g| try out.print(gpa, "{d:.2}", .{g}) else try out.appendSlice(gpa, "null");
        try out.print(gpa, ",\"from\":\"{s}\"}}", .{sug.from.asStr()});
    }
    try out.append(gpa, '}');
}

fn parseSuggestStepsStr(raw: []const u8) ?u32 {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    const v = std.fmt.parseInt(u32, t, 10) catch return null;
    return if (v >= 1 and v <= 100) v else null;
}

fn parseSuggestGuidanceStr(raw: []const u8) ?f32 {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    const v = std.fmt.parseFloat(f32, t) catch return null;
    return if (std.math.isFinite(v) and v >= 1.0 and v <= 30.0) v else null;
}

fn parseOptU32(opt_v: ?std.json.Value) ?u32 {
    const v = opt_v orelse return null;
    return switch (v) {
        .integer => |n| if (n >= 1 and n <= 100) @intCast(n) else null,
        .string => |s| parseSuggestStepsStr(s),
        else => null,
    };
}

fn extractSuggestsFromMetadata(meta: std.json.ObjectMap) ?Suggests {
    var steps: ?u32 = null;
    var guidance: ?f32 = null;
    const step_keys = [_][]const u8{ "modelspec.steps", "recommended_steps", "default_steps", "steps" };
    for (step_keys) |k| {
        if (getNonEmptyStr(meta, k)) |s| {
            if (parseSuggestStepsStr(s)) |v| {
                steps = v;
                break;
            }
        }
    }
    const guid_keys = [_][]const u8{ "modelspec.guidance", "recommended_guidance", "guidance_scale", "true_cfg_scale", "cfg_scale", "guidance", "cfg" };
    for (guid_keys) |k| {
        if (getNonEmptyStr(meta, k)) |s| {
            if (parseSuggestGuidanceStr(s)) |v| {
                guidance = v;
                break;
            }
        }
    }
    if (steps == null and guidance == null) return null;
    return .{ .steps = steps, .guidance = guidance, .from = .metadata };
}

fn extractSuggestsFromSidecar(obj: std.json.ObjectMap) ?Suggests {
    const src_obj = if (obj.get("suggests")) |sv| (if (sv == .object) sv.object else return null) else obj;
    const steps = parseOptU32(src_obj.get("steps"));
    const guid_raw = parseOptF32(src_obj.get("guidance"));
    const guidance: ?f32 = if (guid_raw) |g| (if (g >= 1.0 and g <= 30.0) g else null) else null;
    if (steps == null and guidance == null) return null;
    return .{ .steps = steps, .guidance = guidance, .from = .metadata };
}

fn isDelim(c: u8) bool {
    return !std.ascii.isAlphanumeric(c);
}

fn findTokenIgnoreCase(haystack: []const u8, word: []const u8) bool {
    if (word.len == 0 or word.len > haystack.len) return false;
    var i: usize = 0;
    while (i + word.len <= haystack.len) : (i += 1) {
        if (!std.ascii.eqlIgnoreCase(haystack[i .. i + word.len], word)) continue;
        const left_ok = i == 0 or isDelim(haystack[i - 1]);
        const right_ok = i + word.len == haystack.len or isDelim(haystack[i + word.len]);
        if (left_ok and right_ok) return true;
    }
    return false;
}

/// Scans `text` for `<N>step`, `<N>-step`, `<N>_step`, `<N> step(s)` (`N` in `2..60`, `#187`).
fn findLeadingStepCount(text: []const u8) ?u32 {
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        if (!std.ascii.isDigit(text[i])) continue;
        if (i > 0 and !isDelim(text[i - 1])) {
            while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
            continue;
        }
        const start = i;
        while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
        const num_str = text[start..i];
        var j = i;
        if (j < text.len and (text[j] == '-' or text[j] == '_' or text[j] == ' ')) j += 1;
        if (j + 4 <= text.len and std.ascii.eqlIgnoreCase(text[j .. j + 4], "step")) {
            var end = j + 4;
            if (end < text.len and (text[end] == 's' or text[end] == 'S')) end += 1;
            if (end == text.len or isDelim(text[end])) {
                const n = std.fmt.parseInt(u32, num_str, 10) catch continue;
                if (n >= 2 and n <= 60) return n;
            }
        }
    }
    return null;
}

/// Scans note text for `key[:= ]+<number>` (e.g. `steps: 8`, `cfg 2.5`, `guidance=4.0`).
fn findLabeledNumber(text: []const u8, label: []const u8) ?[]const u8 {
    if (label.len == 0 or label.len >= text.len) return null;
    var i: usize = 0;
    while (i + label.len < text.len) : (i += 1) {
        if (!std.ascii.eqlIgnoreCase(text[i .. i + label.len], label)) continue;
        if (i > 0 and !isDelim(text[i - 1])) continue;
        var j = i + label.len;
        if (j < text.len and std.ascii.isAlphanumeric(text[j])) continue;
        while (j < text.len and (text[j] == ' ' or text[j] == ':' or text[j] == '=' or text[j] == '\t')) : (j += 1) {}
        if (j >= text.len or !std.ascii.isDigit(text[j])) continue;
        const start = j;
        var seen_dot = false;
        while (j < text.len and (std.ascii.isDigit(text[j]) or (!seen_dot and text[j] == '.'))) : (j += 1) {
            if (text[j] == '.') seen_dot = true;
        }
        if (j == text.len or isDelim(text[j])) return text[start..j];
    }
    return null;
}

/// Extracts optional `steps` / `guidance` suggestions from a sidecar `note` (`#187`).
pub fn extractSuggestsFromNote(note_text: []const u8) ?Suggests {
    var steps: ?u32 = findLeadingStepCount(note_text);
    if (steps == null) {
        if (findLabeledNumber(note_text, "steps") orelse findLabeledNumber(note_text, "step")) |ns| {
            if (std.fmt.parseInt(u32, ns, 10) catch null) |v| {
                if (v >= 2 and v <= 60) steps = v;
            }
        }
    }
    var guidance: ?f32 = null;
    if (findLabeledNumber(note_text, "guidance") orelse findLabeledNumber(note_text, "cfg")) |gs| {
        guidance = parseSuggestGuidanceStr(gs);
    } else if (findTokenIgnoreCase(note_text, "turbo") or findTokenIgnoreCase(note_text, "lightning")) {
        guidance = 1.0;
    } else if (steps) |s| {
        if (s <= 12) guidance = 1.0;
    }
    if (steps == null and guidance == null) return null;
    return .{ .steps = steps, .guidance = guidance, .from = .note };
}

/// Best-effort filename stem heuristic (`"4step"`, `"8-step"`, `"turbo"`, `"lightning"`, `#187`).
/// Deliberately ignores unrelated numbers (`v2`, `2.1`, `r64`, dates, `step90000`, `s152`).
pub fn extractSuggestsFromName(stem: []const u8) ?Suggests {
    var steps: ?u32 = findLeadingStepCount(stem);
    var guidance: ?f32 = null;
    const has_turbo = findTokenIgnoreCase(stem, "turbo");
    const has_lightning = findTokenIgnoreCase(stem, "lightning");
    if (steps) |s| {
        if (s <= 12 or has_turbo or has_lightning) guidance = 1.0;
    } else if (has_lightning) {
        steps = 4;
        guidance = 1.0;
    } else if (has_turbo) {
        steps = 8;
        guidance = 1.0;
    }
    if (steps == null and guidance == null) return null;
    return .{ .steps = steps, .guidance = guidance, .from = .name };
}

/// Decoded thumbnail bytes + MIME type returned by `loadThumbnail`.
pub const ThumbnailBytes = struct {
    bytes: []u8,
    mime: []const u8,

    /// Frees the owned thumbnail byte buffer.
    pub fn deinit(self: *ThumbnailBytes, gpa: Allocator) void {
        gpa.free(self.bytes);
        self.* = undefined;
    }
};

/// Loads a LoRA thumbnail from `modelspec.thumbnail` in the header, else a sidecar image file (`#176`).
pub fn loadThumbnail(gpa: Allocator, io: std.Io, abs_path: []const u8) Allocator.Error!?ThumbnailBytes {
    // 1. Check `modelspec.thumbnail` data URI in header.
    if (try readSafetensorsHeaderJson(gpa, io, abs_path)) |hdr_json| {
        defer gpa.free(hdr_json);
        if (std.json.parseFromSlice(std.json.Value, gpa, hdr_json, .{}) catch null) |parsed| {
            defer parsed.deinit();
            if (parsed.value == .object) {
                if (parsed.value.object.get("__metadata__")) |mv| {
                    if (mv == .object) {
                        if (getNonEmptyStr(mv.object, "modelspec.thumbnail")) |uri| {
                            if (decodeDataUri(gpa, uri)) |thumb| return thumb;
                        }
                    }
                }
            }
        }
    }

    // 2. Fallback to sidecar image (`<stem>.png/.jpg/.jpeg/.webp`).
    if (try findSidecarThumbPath(gpa, io, abs_path)) |sc| {
        defer gpa.free(sc.path);
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, sc.path, gpa, .limited(8 << 20)) catch return null;
        return .{ .bytes = bytes, .mime = sc.mime };
    }
    return null;
}

fn decodeDataUri(gpa: Allocator, uri: []const u8) ?ThumbnailBytes {
    if (!std.mem.startsWith(u8, uri, "data:")) return null;
    const comma = std.mem.findScalar(u8, uri, ',') orelse return null;
    const meta = uri["data:".len..comma];
    const semi = std.mem.findScalar(u8, meta, ';') orelse return null;
    if (!std.mem.eql(u8, meta[semi + 1 ..], "base64")) return null;
    const raw_mime = meta[0..semi];
    const mime: []const u8 = if (std.mem.eql(u8, raw_mime, "image/jpeg") or std.mem.eql(u8, raw_mime, "image/jpg"))
        "image/jpeg"
    else if (std.mem.eql(u8, raw_mime, "image/png"))
        "image/png"
    else if (std.mem.eql(u8, raw_mime, "image/webp"))
        "image/webp"
    else
        return null;

    const payload = uri[comma + 1 ..];
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(gpa);
    clean.ensureTotalCapacity(gpa, payload.len) catch return null;
    for (payload) |ch| {
        if (ch != ' ' and ch != '\t' and ch != '\r' and ch != '\n') clean.appendAssumeCapacity(ch);
    }
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(clean.items) catch return null;
    const bytes = gpa.alloc(u8, dec_len) catch return null;
    std.base64.standard.Decoder.decode(bytes, clean.items) catch {
        gpa.free(bytes);
        return null;
    };
    return .{ .bytes = bytes, .mime = mime };
}

/// Decodes `%XX` percent-encoding in URL path segments (`GET /v1/images/loras/<id>/thumbnail`).
pub fn percentDecode(gpa: Allocator, raw: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, raw.len);
    var i: usize = 0;
    while (i < raw.len) {
        if (raw[i] == '%' and i + 2 < raw.len) {
            if (std.fmt.parseInt(u8, raw[i + 1 .. i + 3], 16) catch null) |byte| {
                try out.append(gpa, byte);
                i += 3;
                continue;
            }
        }
        try out.append(gpa, raw[i]);
        i += 1;
    }
    return try out.toOwnedSlice(gpa);
}

/// Extracts a single query parameter value (`?model=<val>`) from `query`.
pub fn queryParam(query: []const u8, key: []const u8) ?[]const u8 {
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |pair| {
        const eq = std.mem.findScalar(u8, pair, '=') orelse continue;
        if (std.mem.eql(u8, pair[0..eq], key)) return pair[eq + 1 ..];
    }
    return null;
}

/// Handles `GET /v1/images/loras[?model=<id>]` and `GET /v1/images/loras/<id>/thumbnail` (`#176`).
pub fn handleGetRoute(
    gpa: Allocator,
    io: std.Io,
    catalog: ?*LoraCatalog,
    loras_dir: ?[]const u8,
    backends: []const image_gen.ImageGenBackend,
    req: *std.http.Server.Request,
    path: []const u8,
    query: []const u8,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    if (std.mem.eql(u8, path, "/v1/images/loras")) {
        const raw_model = queryParam(query, "model");
        const decoded_model = if (raw_model) |m| try percentDecode(gpa, m) else null;
        defer if (decoded_model) |dm| gpa.free(dm);

        var local_cat: LoraCatalog = .{};
        defer local_cat.deinit(gpa);
        const cat = catalog orelse &local_cat;
        const body = try cat.renderListJson(gpa, io, loras_dir, backends, decoded_model);
        defer gpa.free(body);
        try req.respond(body, .{ .status = .ok, .extra_headers = &transport.json_headers });
        return;
    }

    const prefix = "/v1/images/loras/";
    const suffix = "/thumbnail";
    if (std.mem.startsWith(u8, path, prefix) and std.mem.endsWith(u8, path, suffix) and path.len > prefix.len + suffix.len) {
        const dir = loras_dir orelse {
            try media_store_mod.respondCodedError(req, .not_found, "lora_not_found", "image_loras_dir is not configured");
            return;
        };
        const raw_id = path[prefix.len .. path.len - suffix.len];
        const id = try percentDecode(gpa, raw_id);
        defer gpa.free(id);

        const img_http = @import("image_http.zig");
        const abs_path = img_http.resolveLoraPath(gpa, io, dir, id) catch {
            try media_store_mod.respondCodedError(req, .not_found, "lora_not_found", "LoRA file not found");
            return;
        };
        defer gpa.free(abs_path);

        var thumb = (try loadThumbnail(gpa, io, abs_path)) orelse {
            try media_store_mod.respondCodedError(req, .not_found, "thumbnail_not_found", "LoRA has no thumbnail");
            return;
        };
        defer thumb.deinit(gpa);

        const hdrs = [_]std.http.Header{
            .{ .name = "content-type", .value = thumb.mime },
            .{ .name = "cache-control", .value = "public, max-age=3600" },
        } ++ transport.cors_headers;
        try req.respond(thumb.bytes, .{ .status = .ok, .extra_headers = &hdrs });
        return;
    }

    try media_store_mod.respondCodedError(req, .not_found, "not_found", "unknown image LoRA endpoint");
}

fn startsWithIgnoreCase(haystack: []const u8, prefix: []const u8) bool {
    if (prefix.len == 0 or prefix.len > haystack.len) return false;
    return std.ascii.eqlIgnoreCase(haystack[0..prefix.len], prefix);
}

// ============================================================================
// Unit Tests (#176)
// ============================================================================

fn writeSyntheticSafetensors(io: std.Io, path: []const u8, hdr_json: []const u8, data_len: usize) !void {
    const f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(hdr_json.len), .little);
    try f.writePositionalAll(io, &len_buf, 0);
    try f.writePositionalAll(io, hdr_json, 8);
    if (data_len > 0) {
        // Sparse-extend to exact data_len so SafetensorsFile.open validates file length cleanly.
        const zero = [_]u8{0};
        try f.writePositionalAll(io, &zero, 8 + hdr_json.len + data_len - 1);
    }
}

test "LoraCatalog parses metadata fixtures, sidecar overrides, thumbnails, broken headers, and mtime cache (#176)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try gpa.print(".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer gpa.free(dir_path);

    // 1. Compatible Qwen-Image-2.1 LoRA with modelspec.title, trigger_phrase, architecture, and base64 thumbnail.
    const a_bytes: u64 = 16 * 4096 * 2;
    const b_bytes: u64 = 4096 * 16 * 2;
    const p_good = try std.Io.Dir.path.join(gpa, &.{ dir_path, "good_qwen21.safetensors" });
    defer gpa.free(p_good);
    const hdr_good = try gpa.print(
        "{{\"__metadata__\":{{\"modelspec.title\":\"Good Style\",\"modelspec.architecture\":\"Qwen-Image-2.1/lora\"," ++
            "\"modelspec.trigger_phrase\":\"cinematic glow, soft light\"," ++
            "\"modelspec.thumbnail\":\"data:image/png;base64,iVBORw0KGgo=\"}}," ++
            "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight\":{{\"dtype\":\"BF16\",\"shape\":[16,4096],\"data_offsets\":[0,{d}]}}," ++
            "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight\":{{\"dtype\":\"BF16\",\"shape\":[4096,16],\"data_offsets\":[{d},{d}]}}}}",
        .{ a_bytes, a_bytes, a_bytes + b_bytes },
    );
    defer gpa.free(hdr_good);
    try writeSyntheticSafetensors(io, p_good, hdr_good, @intCast(a_bytes + b_bytes));

    // 2. Wrong-model LoRA (60 layers of 1536) with ss_output_name + ss_tag_frequency.
    const wa_bytes: u64 = 8 * 1536 * 2;
    const wb_bytes: u64 = 1536 * 8 * 2;
    const p_wrong = try std.Io.Dir.path.join(gpa, &.{ dir_path, "other_model.safetensors" });
    defer gpa.free(p_wrong);
    const hdr_wrong = try gpa.print(
        "{{\"__metadata__\":{{\"ss_output_name\":\"MossChar\",\"ss_base_model_version\":\"moss_image\"," ++
            "\"ss_tag_frequency\":\"{{\\\"1_bucket\\\":{{\\\"char_alpha\\\":42,\\\"portrait\\\":10}}}}\"}}," ++
            "\"transformer_blocks.59.attn.to_q.lora_down.weight\":{{\"dtype\":\"BF16\",\"shape\":[8,1536],\"data_offsets\":[0,{d}]}}," ++
            "\"transformer_blocks.59.attn.to_q.lora_up.weight\":{{\"dtype\":\"BF16\",\"shape\":[1536,8],\"data_offsets\":[{d},{d}]}}}}",
        .{ wa_bytes, wa_bytes, wa_bytes + wb_bytes },
    );
    defer gpa.free(hdr_wrong);
    try writeSyntheticSafetensors(io, p_wrong, hdr_wrong, @intCast(wa_bytes + wb_bytes));

    // 3. No-metadata compatible LoRA + sidecar JSON override + sidecar PNG thumbnail.
    const p_sc = try std.Io.Dir.path.join(gpa, &.{ dir_path, "sidecar_test.safetensors" });
    defer gpa.free(p_sc);
    const hdr_nometa = try gpa.print(
        "{{\"diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight\":{{\"dtype\":\"BF16\",\"shape\":[16,4096],\"data_offsets\":[0,{d}]}}," ++
            "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight\":{{\"dtype\":\"BF16\",\"shape\":[4096,16],\"data_offsets\":[{d},{d}]}}}}",
        .{ a_bytes, a_bytes, a_bytes + b_bytes },
    );
    defer gpa.free(hdr_nometa);
    try writeSyntheticSafetensors(io, p_sc, hdr_nometa, @intCast(a_bytes + b_bytes));
    const p_sc_json = try std.Io.Dir.path.join(gpa, &.{ dir_path, "sidecar_test.json" });
    defer gpa.free(p_sc_json);
    {
        const jf = try std.Io.Dir.cwd().createFile(io, p_sc_json, .{});
        defer jf.close(io);
        try jf.writePositionalAll(io, "{\"title\":\"Custom Title\",\"triggers\":[\"mytrigger\"],\"strength\":{\"default\":0.75,\"min\":0.1,\"max\":1.2},\"note\":\"tested ok\"}", 0);
    }
    const p_sc_png = try std.Io.Dir.path.join(gpa, &.{ dir_path, "sidecar_test.png" });
    defer gpa.free(p_sc_png);
    {
        const pf = try std.Io.Dir.cwd().createFile(io, p_sc_png, .{});
        defer pf.close(io);
        try pf.writePositionalAll(io, "\x89PNG\r\n\x1a\nSIDE", 0);
    }

    // 4. Broken header file: must still list cleanly with models=[] instead of crashing.
    const p_broken = try std.Io.Dir.path.join(gpa, &.{ dir_path, "broken.safetensors" });
    defer gpa.free(p_broken);
    {
        const bf = try std.Io.Dir.cwd().createFile(io, p_broken, .{});
        defer bf.close(io);
        try bf.writePositionalAll(io, "NOT_A_SAFETENSORS_FILE", 0);
    }

    var dummy: u8 = 0;
    const backends = [_]image_gen.ImageGenBackend{.{
        .ctx = &dummy,
        .model_name = "qwen-image-2.1-turbo",
        .meta = .{ .supports_lora = true },
        .generateFn = struct {
            fn f(_: *anyopaque, _: Allocator, _: std.Io, _: image_gen.pipeline.GenerateRequest) image_gen.pipeline.Error!image_gen.pipeline.GenerateResult {
                return error.InvalidPrompt;
            }
        }.f,
    }};

    var cat: LoraCatalog = .{};
    defer cat.deinit(gpa);

    // Cold scan parses all 4 files.
    const list1 = try cat.renderListJson(gpa, io, dir_path, &backends, null);
    defer gpa.free(list1);
    try std.testing.expectEqual(@as(u64, 4), cat.parse_count.load(.acquire));

    // Verify JSON fields across all 4 fixtures (#176, #184):
    // `title` is filename stem (or sidecar override), never training metadata; `trained_as` carries differing metadata; `file` carries full path.
    try std.testing.expect(std.mem.find(u8, list1, "\"title\":\"good_qwen21\"") != null);
    try std.testing.expect(std.mem.find(u8, list1, "\"trained_as\":\"Good Style\"") != null);
    try std.testing.expect(std.mem.find(u8, list1, "good_qwen21.safetensors\"") != null);
    try std.testing.expect(std.mem.find(u8, list1, "\"triggers\":[\"cinematic glow\",\"soft light\"]") != null);
    try std.testing.expect(std.mem.find(u8, list1, "\"title\":\"other_model\"") != null);
    try std.testing.expect(std.mem.find(u8, list1, "\"trained_as\":\"MossChar\"") != null);
    try std.testing.expect(std.mem.find(u8, list1, "\"triggers\":[\"char_alpha\",\"portrait\"]") != null);
    try std.testing.expect(std.mem.find(u8, list1, "\"title\":\"Custom Title\"") != null);
    try std.testing.expect(std.mem.find(u8, list1, "\"note\":\"tested ok\"") != null);
    try std.testing.expect(std.mem.find(u8, list1, "\"id\":\"broken\"") != null);

    // Warm scan hits cache (0 re-parses!).
    const list2 = try cat.renderListJson(gpa, io, dir_path, &backends, "qwen-image-2.1-turbo");
    defer gpa.free(list2);
    try std.testing.expectEqual(@as(u64, 4), cat.parse_count.load(.acquire));
    // Model filter excludes incompatible & broken LoRAs.
    try std.testing.expect(std.mem.find(u8, list2, "\"id\":\"good_qwen21\"") != null);
    try std.testing.expect(std.mem.find(u8, list2, "\"id\":\"sidecar_test\"") != null);
    try std.testing.expect(std.mem.find(u8, list2, "\"id\":\"other_model\"") == null);
    try std.testing.expect(std.mem.find(u8, list2, "\"id\":\"broken\"") == null);

    // Modify sidecar JSON -> cache detects size change and refreshes ONLY that entry (+1 parse).
    {
        const jf = try std.Io.Dir.cwd().createFile(io, p_sc_json, .{});
        defer jf.close(io);
        try jf.writePositionalAll(io, "{\"title\":\"Updated Sidecar Title\",\"note\":\"refreshed!\"}", 0);
    }
    const list3 = try cat.renderListJson(gpa, io, dir_path, &backends, null);
    defer gpa.free(list3);
    try std.testing.expectEqual(@as(u64, 5), cat.parse_count.load(.acquire));
    try std.testing.expect(std.mem.find(u8, list3, "\"title\":\"Updated Sidecar Title\"") != null);

    // Verify mismatch reason for wrong-model LoRA (`60 layers of 1536, this model has 32 of 4096`).
    var rbuf: [160]u8 = undefined;
    const chk = try cat.inspectByPath(gpa, io, "other_model", p_wrong, &rbuf);
    try std.testing.expect(!chk.compatible_qwen21);
    try std.testing.expect(std.mem.find(u8, rbuf[0..chk.reason_len], "60 layers of 1536") != null);
    try std.testing.expect(std.mem.find(u8, rbuf[0..chk.reason_len], "32 of 4096") != null);

    // Verify both embedded and sidecar thumbnails load cleanly.
    var th1 = (try loadThumbnail(gpa, io, p_good)).?;
    defer th1.deinit(gpa);
    try std.testing.expectEqualStrings("image/png", th1.mime);
    try std.testing.expect(std.mem.startsWith(u8, th1.bytes, "\x89PNG\r\n\x1a\n"));

    var th2 = (try loadThumbnail(gpa, io, p_sc)).?;
    defer th2.deinit(gpa);
    try std.testing.expectEqualStrings("image/png", th2.mime);
    try std.testing.expectEqualStrings("\x89PNG\r\n\x1a\nSIDE", th2.bytes);
}

test "LoraCatalog suggests extraction from metadata, note, name, and false-positive guard (#187)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Name heuristics: real distilled names match; unrelated numbers produce null!
    const s_4step = extractSuggestsFromName("Qwen-Image-2.1-viggle-turbo-4step-lora-r64").?;
    try std.testing.expectEqual(@as(?u32, 4), s_4step.steps);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), s_4step.guidance.?, 1e-6);
    try std.testing.expectEqual(SuggestSource.name, s_4step.from);

    const s_8step = extractSuggestsFromName("QwenImage_8Step_merge_20260927_105702").?;
    try std.testing.expectEqual(@as(?u32, 8), s_8step.steps);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), s_8step.guidance.?, 1e-6);
    try std.testing.expectEqual(SuggestSource.name, s_8step.from);

    const s_dash = extractSuggestsFromName("chatrlabs-omni-turbo-8-step-fp32").?;
    try std.testing.expectEqual(@as(?u32, 8), s_dash.steps);
    try std.testing.expectEqual(SuggestSource.name, s_dash.from);

    const s_light = extractSuggestsFromName("my_lightning_style").?;
    try std.testing.expectEqual(@as(?u32, 4), s_light.steps);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), s_light.guidance.?, 1e-6);
    try std.testing.expectEqual(SuggestSource.name, s_light.from);

    const s_turbo = extractSuggestsFromName("portrait_turbo_v2").?;
    try std.testing.expectEqual(@as(?u32, 8), s_turbo.steps);
    try std.testing.expectEqual(SuggestSource.name, s_turbo.from);

    // Unrelated numbers MUST NOT trigger false positives!
    try std.testing.expect(extractSuggestsFromName("bfs_head_v1.1_qwen_2.1") == null);
    try std.testing.expect(extractSuggestsFromName("NSFW Qwen by TheseAlpacas V2") == null);
    try std.testing.expect(extractSuggestsFromName("nicegirls_v2_qwen21") == null);
    try std.testing.expect(extractSuggestsFromName("0_MEILLEUR__v12_s234_r8_4e-4_4914vues") == null);
    try std.testing.expect(extractSuggestsFromName("qwen-image-2.1-step90000-r64") == null);

    // 2. Note extraction.
    const n1 = extractSuggestsFromNote("Run at 4 steps, cfg 1.0 on Base").?;
    try std.testing.expectEqual(@as(?u32, 4), n1.steps);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), n1.guidance.?, 1e-6);
    try std.testing.expectEqual(SuggestSource.note, n1.from);

    const n2 = extractSuggestsFromNote("Best with steps: 30 and guidance=2.5").?;
    try std.testing.expectEqual(@as(?u32, 30), n2.steps);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), n2.guidance.?, 1e-6);
    try std.testing.expectEqual(SuggestSource.note, n2.from);

    try std.testing.expect(extractSuggestsFromNote("Trained on 500 portrait photos v2") == null);

    // 3. End-to-end JSON serialization & priority (metadata > note > name > none).
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

    const a_b: u64 = 16 * 4096 * 2;
    const b_b: u64 = 4096 * 16 * 2;

    // File A: metadata wins over note and name.
    const hdr_meta = try gpa.print(
        "{{\"__metadata__\":{{\"modelspec.steps\":\"12\",\"modelspec.guidance\":\"2.5\"}}," ++
            "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight\":{{\"dtype\":\"BF16\",\"shape\":[16,4096],\"data_offsets\":[0,{d}]}}," ++
            "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight\":{{\"dtype\":\"BF16\",\"shape\":[4096,16],\"data_offsets\":[{d},{d}]}}}}",
        .{ a_b, a_b, a_b + b_b },
    );
    defer gpa.free(hdr_meta);
    const p_meta = try std.Io.Dir.path.join(gpa, &.{ dir_path, "meta_4step_lora.safetensors" });
    defer gpa.free(p_meta);
    try writeSyntheticSafetensors(io, p_meta, hdr_meta, a_b + b_b);

    // File B: note wins over name.
    const hdr_plain = try gpa.print(
        "{{\"diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight\":{{\"dtype\":\"BF16\",\"shape\":[16,4096],\"data_offsets\":[0,{d}]}}," ++
            "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight\":{{\"dtype\":\"BF16\",\"shape\":[4096,16],\"data_offsets\":[{d},{d}]}}}}",
        .{ a_b, a_b, a_b + b_b },
    );
    defer gpa.free(hdr_plain);
    const p_note = try std.Io.Dir.path.join(gpa, &.{ dir_path, "note_8step_lora.safetensors" });
    defer gpa.free(p_note);
    try writeSyntheticSafetensors(io, p_note, hdr_plain, a_b + b_b);
    {
        const jf = try tmp.dir.createFile(io, "note_8step_lora.json", .{});
        defer jf.close(io);
        try jf.writePositionalAll(io, "{\"note\":\"use 6 steps, guidance 3.0\"}", 0);
    }

    // File C: name guess only.
    const p_name = try std.Io.Dir.path.join(gpa, &.{ dir_path, "style_4step_v2.safetensors" });
    defer gpa.free(p_name);
    try writeSyntheticSafetensors(io, p_name, hdr_plain, a_b + b_b);
    // File D: no suggests at all (unrelated numbers in name).
    const p_none = try std.Io.Dir.path.join(gpa, &.{ dir_path, "portrait_v2_r64_20260927.safetensors" });
    defer gpa.free(p_none);
    try writeSyntheticSafetensors(io, p_none, hdr_plain, a_b + b_b);

    var cat: LoraCatalog = .{};
    defer cat.deinit(gpa);
    const json = try cat.renderListJson(gpa, io, dir_path, &.{}, null);
    defer gpa.free(json);

    try std.testing.expect(std.mem.find(u8, json, "\"id\":\"meta_4step_lora\"") != null);
    try std.testing.expect(std.mem.find(u8, json, "\"suggests\":{\"steps\":12,\"guidance\":2.50,\"from\":\"metadata\"}") != null);
    try std.testing.expect(std.mem.find(u8, json, "\"suggests\":{\"steps\":6,\"guidance\":3.00,\"from\":\"note\"}") != null);
    try std.testing.expect(std.mem.find(u8, json, "\"suggests\":{\"steps\":4,\"guidance\":1.00,\"from\":\"name\"}") != null);

    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
    defer parsed.deinit();
    var checked_d = false;
    for (parsed.value.object.get("loras").?.array.items) |item| {
        if (std.mem.eql(u8, item.object.get("id").?.string, "portrait_v2_r64_20260927")) {
            try std.testing.expect(item.object.get("suggests") == null);
            checked_d = true;
        }
    }
    try std.testing.expect(checked_d);
}

test "LoraCatalog separates Qwen-Image-2.1 and Ideogram 4.6 LoRA/LoKr families (#186)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

    // 1. Qwen-Image-2.1 LoRA.
    const qa_b: u64 = 16 * 4096 * 2;
    const qb_b: u64 = 4096 * 16 * 2;
    const hdr_q = try gpa.print(
        "{{\"diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight\":{{\"dtype\":\"BF16\",\"shape\":[16,4096],\"data_offsets\":[0,{d}]}}," ++
            "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight\":{{\"dtype\":\"BF16\",\"shape\":[4096,16],\"data_offsets\":[{d},{d}]}}}}",
        .{ qa_b, qa_b, qa_b + qb_b },
    );
    defer gpa.free(hdr_q);
    const p_q = try std.Io.Dir.path.join(gpa, &.{ dir_path, "qwen_style.safetensors" });
    defer gpa.free(p_q);
    try writeSyntheticSafetensors(io, p_q, hdr_q, qa_b + qb_b);

    // 2. Ideogram 4.6 full-matrix LoKr.
    const w1_b: u64 = 4 * 4 * 2;
    const w2_b: u64 = 3456 * 1152 * 2;
    const hdr_i = try gpa.print(
        "{{\"diffusion_model.layers.0.attention.qkv.lokr_w1\":{{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,{d}]}}," ++
            "\"diffusion_model.layers.0.attention.qkv.lokr_w2\":{{\"dtype\":\"BF16\",\"shape\":[3456,1152],\"data_offsets\":[{d},{d}]}}}}",
        .{ w1_b, w1_b, w1_b + w2_b },
    );
    defer gpa.free(hdr_i);
    const p_i = try std.Io.Dir.path.join(gpa, &.{ dir_path, "ideo_realism_lokr.safetensors" });
    defer gpa.free(p_i);
    try writeSyntheticSafetensors(io, p_i, hdr_i, w1_b + w2_b);

    var dummy: u8 = 0;
    const dummy_fn = struct {
        fn f(_: *anyopaque, _: Allocator, _: std.Io, _: image_gen.pipeline.GenerateRequest) image_gen.pipeline.Error!image_gen.pipeline.GenerateResult {
            return error.InvalidPrompt;
        }
    }.f;
    const backends = [_]image_gen.ImageGenBackend{
        .{ .ctx = &dummy, .model_name = "qwen-image-2.1-turbo", .meta = .{ .family = "Qwen-Image-2.1", .supports_lora = true }, .generateFn = dummy_fn },
        .{ .ctx = &dummy, .model_name = "ideogram-4.6", .meta = .{ .family = "Ideogram-4.6", .supports_lora = true }, .generateFn = dummy_fn },
    };

    var cat: LoraCatalog = .{};
    defer cat.deinit(gpa);

    const list_ideo = try cat.renderListJson(gpa, io, dir_path, &backends, "ideogram-4.6");
    defer gpa.free(list_ideo);
    try std.testing.expect(std.mem.find(u8, list_ideo, "\"id\":\"ideo_realism_lokr\"") != null);
    try std.testing.expect(std.mem.find(u8, list_ideo, "\"id\":\"qwen_style\"") == null);

    const list_qwen = try cat.renderListJson(gpa, io, dir_path, &backends, "qwen-image-2.1-turbo");
    defer gpa.free(list_qwen);
    try std.testing.expect(std.mem.find(u8, list_qwen, "\"id\":\"qwen_style\"") != null);
    try std.testing.expect(std.mem.find(u8, list_qwen, "\"id\":\"ideo_realism_lokr\"") == null);

    var rbuf: [160]u8 = undefined;
    const chk_i = try cat.inspectByPath(gpa, io, "ideo_realism_lokr", p_i, &rbuf);
    try std.testing.expect(chk_i.isCompatible("Ideogram-4.6"));
    try std.testing.expect(!chk_i.isCompatible("Qwen-Image-2.1"));
}
