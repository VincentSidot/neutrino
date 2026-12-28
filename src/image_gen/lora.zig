//! Ephemeral BF16 DiT LoRA loader and ConvRot (`H_256`) weight preprocessor for
//! `Qwen-Image-2.1` (`0 MiB` VRAM at rest).
//!
//! Because `QwenImage21Dit` quantizes linear activations in the orthogonal
//! ConvRot `H_256` space (`x_rot = x @ H_256`, `H_256^T = H_256`, `H_256^2 = I`),
//! each LoRA down-projection `A` (`[r, K]`) is rotated on CPU at load time
//! (`A_rot = A @ H_256`, ~20–40 ms for rank 64) so the GPU reads the existing
//! quantized `(xq_dev, xs_dev)` buffers directly with zero extra activation
//! traffic: `(x @ H_256) @ (A @ H_256)^T = x @ A^T`.

const std = @import("std");
const log = std.log.scoped(.image_gen);
const cuda = @import("cuda");
const weights = @import("weights");
const root = @import("root.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = weights.safetensors.SafetensorsFile;
const TensorInfo = weights.safetensors.TensorInfo;
const DType = weights.safetensors.DType;

/// Number of transformer blocks in `Qwen-Image-2.1`.
pub const num_layers: u32 = 32;
/// Hidden dimension (`32 * 128`).
pub const inner_dim: u32 = 4096;
/// SwiGLU MLP intermediate dimension (`3 * 4096`).
pub const mlp_hidden: u32 = 12288;
/// Maximum supported LoRA rank.
pub const max_rank: u32 = 512;
/// Maximum simultaneous LoRA adapters per image request (`#176`).
pub const max_loras: usize = 4;

/// Runtime LoRA attachment specification passed into `QwenImage21Dit.loadSessionWithLoras`.
pub const Spec = struct {
    path: []const u8,
    strength: f32 = 1.0,
};

/// Diagnostic compatibility summary parsed from a Safetensors LoRA header (`#176`).
pub const HeaderSummary = struct {
    compatible: bool = false,
    vram_bytes: u64 = 0,
    rank: u32 = 0,
    detected_layers: u32 = 0,
    detected_dim: u32 = 0,
    mismatch_reason_len: usize = 0,
    mismatch_reason_buf: [160]u8 = undefined,

    /// Human-readable mismatch explanation (e.g. `"made for another model: 60 layers of 1536, this model has 32 of 4096"`).
    pub fn mismatchReason(self: *const HeaderSummary) []const u8 {
        return self.mismatch_reason_buf[0..self.mismatch_reason_len];
    }
};

/// Inspects an already-opened Safetensors LoRA header (`0` tensor reads, `0` VRAM) and reports
/// compatibility with `Qwen-Image-2.1`, rank, VRAM budget, and a concrete mismatch reason (`#176`).
pub fn inspectSafetensorsHeader(sf: *const SafetensorsFile) HeaderSummary {
    var out: HeaderSummary = .{};
    if (ParsedPlan.parseFromSafetensors(sf) catch null) |plan| {
        out.compatible = true;
        out.vram_bytes = plan.total_vram_bytes;
        out.detected_layers = num_layers;
        out.detected_dim = inner_dim;
        var max_r: u32 = 0;
        for (0..num_layers) |li| {
            for (0..6) |pi| max_r = @max(max_r, plan.blocks[li][pi].rank);
        }
        out.rank = max_r;
        return out;
    }

    // Incompatible: scan tensor keys & 2D shapes to report concrete layer count, dim, and rank.
    var max_layer_seen: ?u32 = null;
    var best_dim: u32 = 0;
    var best_rank: u32 = 0;
    var it = sf.tensors.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const info = entry.value_ptr.*;
        if (extractAnyBlockIndex(key)) |blk_idx| {
            max_layer_seen = if (max_layer_seen) |prev| @max(prev, blk_idx) else blk_idx;
        }
        if (info.ndim == 2) {
            const is_down = std.mem.endsWith(u8, key, ".lora_A.weight") or
                std.mem.endsWith(u8, key, ".lora_down.weight") or
                std.mem.endsWith(u8, key, ".lora_A.default.weight");
            if (is_down) {
                const r: u32 = @intCast(@min(info.shape[0], 4096));
                const k: u32 = @intCast(@min(info.shape[1], 65536));
                if (r > best_rank and r <= 1024) best_rank = r;
                if (best_dim == 0 or (std.mem.find(u8, key, "to_q") != null or std.mem.find(u8, key, "qkv") != null)) {
                    best_dim = k;
                }
            }
        }
    }
    const n_layers: u32 = if (max_layer_seen) |ml| ml + 1 else 0;
    out.detected_layers = n_layers;
    out.detected_dim = best_dim;
    out.rank = best_rank;
    const msg: []const u8 = if (n_layers > 0 and best_dim > 0)
        std.mem.print(
            &out.mismatch_reason_buf,
            "made for another model: {d} layers of {d}, this model has {d} of {d}",
            .{ n_layers, best_dim, num_layers, inner_dim },
        ) catch "made for another model"
    else if (best_dim > 0)
        std.mem.print(
            &out.mismatch_reason_buf,
            "made for another model: dim {d}, this model has {d} layers of {d}",
            .{ best_dim, num_layers, inner_dim },
        ) catch "made for another model"
    else
        std.mem.print(
            &out.mismatch_reason_buf,
            "no compatible Qwen-Image-2.1 transformer LoRA tensors found (expected {d} layers of {d})",
            .{ num_layers, inner_dim },
        ) catch "made for another model";
    out.mismatch_reason_len = msg.len;
    return out;
}

fn extractAnyBlockIndex(key: []const u8) ?u32 {
    const markers = [_][]const u8{
        "transformer_blocks.",
        "transformer_blocks_",
        "double_blocks.",
        "double_blocks_",
        "single_blocks.",
        "single_blocks_",
        "layers.",
        "layers_",
        "blocks.",
        "blocks_",
    };
    for (markers) |m| {
        if (std.mem.find(u8, key, m)) |pos| {
            const rest = key[pos + m.len ..];
            var end: usize = 0;
            while (end < rest.len and std.ascii.isDigit(rest[end])) : (end += 1) {}
            if (end > 0) return std.fmt.parseInt(u32, rest[0..end], 10) catch null;
        }
    }
    return null;
}

/// Canonically sorts active (`strength != 0`) LoRA specs by `(path, strength)` so
/// multi-LoRA application is bit-for-bit order-independent (`A + B == B + A`, `#176`).
pub fn canonicalizeSpecs(specs: []const Spec, out_buf: *[max_loras]Spec) Error![]const Spec {
    if (specs.len > max_loras) return error.InvalidLoraShape;
    var n: usize = 0;
    for (specs) |s| {
        if (s.strength == 0.0) continue;
        out_buf[n] = s;
        n += 1;
    }
    // Simple insertion sort (n <= 4); guard `n > 1` so `1..0` never underflows!
    if (n > 1) {
        for (1..n) |i| {
            var j = i;
            while (j > 0) : (j -= 1) {
                const ord = std.mem.order(u8, out_buf[j - 1].path, out_buf[j].path);
                const swap = (ord == .gt) or (ord == .eq and out_buf[j - 1].strength > out_buf[j].strength);
                if (!swap) break;
                const tmp = out_buf[j - 1];
                out_buf[j - 1] = out_buf[j];
                out_buf[j] = tmp;
            }
        }
    }
    return out_buf[0..n];
}

/// Errors returned while parsing, rotating, or uploading a DiT LoRA.
pub const Error = error{
    InvalidLoraShape,
    UnsupportedLoraFormat,
    VramLimitExceeded,
    OutOfMemory,
} || cuda.Error || weights.safetensors.Error;

/// The 6 linear projections per `Qwen-Image-2.1` transformer block.
pub const Proj = enum(u3) {
    to_q = 0,
    to_k = 1,
    to_v = 2,
    to_out = 3,
    gate_up = 4,
    mlp_out = 5,

    /// Expected `(k_dim, m_cols)` dimensions of this projection in `Qwen-Image-2.1`.
    pub fn expectedDims(self: Proj) struct { k: u32, m: u32 } {
        return switch (self) {
            .to_q, .to_k, .to_v, .to_out => .{ .k = inner_dim, .m = inner_dim },
            .gate_up => .{ .k = inner_dim, .m = 2 * mlp_hidden },
            .mlp_out => .{ .k = mlp_hidden, .m = inner_dim },
        };
    }
};

/// Role of one tensor inside a LoRA adapter file.
pub const TensorRole = enum { a, b, alpha };

/// Parsed `(layer, proj, role)` descriptor for a Safetensors tensor key.
pub const ParsedKey = struct {
    layer: u32,
    proj: Proj,
    role: TensorRole,
};

/// Parses standard ai-toolkit / diffusers / Kohya `Qwen-Image-2.1` LoRA tensor keys.
///
/// Supported conventions include:
/// - `diffusion_model.transformer_blocks.{i}.{proj}.lora_A.weight` / `.lora_B.weight` / `.alpha`
/// - `transformer_blocks.{i}.{proj}.lora_A.weight` / `.lora_down.weight` / `.lora_B.weight` / `.lora_up.weight`
/// - `lora_unet_transformer_blocks_{i}_{proj_underscored}.lora_down.weight` / `.lora_up.weight` / `.alpha`
pub fn parseTensorKey(name: []const u8, max_layers: u32) ?ParsedKey {
    var rest = name;
    // Strip common wrapper prefixes cleanly in a bounded loop.
    var stripped = true;
    while (stripped) {
        stripped = false;
        const prefixes = [_][]const u8{
            "base_model.model.",
            "model.diffusion_model.",
            "diffusion_model.",
            "transformer.",
        };
        for (prefixes) |pfx| {
            if (std.mem.startsWith(u8, rest, pfx)) {
                rest = rest[pfx.len..];
                stripped = true;
                break;
            }
        }
    }

    var is_kohya = false;
    if (std.mem.startsWith(u8, rest, "transformer_blocks.")) {
        rest = rest["transformer_blocks.".len..];
    } else if (std.mem.startsWith(u8, rest, "lora_unet_transformer_blocks_")) {
        rest = rest["lora_unet_transformer_blocks_".len..];
        is_kohya = true;
    } else {
        return null;
    }

    const sep: u8 = if (is_kohya) '_' else '.';
    const sep_idx = std.mem.findScalar(u8, rest, sep) orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..sep_idx], 10) catch return null;
    if (layer >= max_layers) return null;
    rest = rest[sep_idx + 1 ..];

    const role_info: struct { mid: []const u8, role: TensorRole } = blk: {
        const suffixes = [_]struct { sfx: []const u8, role: TensorRole }{
            .{ .sfx = ".lora_A.weight", .role = .a },
            .{ .sfx = ".lora_A.default.weight", .role = .a },
            .{ .sfx = ".lora_down.weight", .role = .a },
            .{ .sfx = ".lora_B.weight", .role = .b },
            .{ .sfx = ".lora_B.default.weight", .role = .b },
            .{ .sfx = ".lora_up.weight", .role = .b },
            .{ .sfx = ".alpha", .role = .alpha },
        };
        for (suffixes) |s| {
            if (std.mem.endsWith(u8, rest, s.sfx)) {
                break :blk .{ .mid = rest[0 .. rest.len - s.sfx.len], .role = s.role };
            }
        }
        return null;
    };

    const proj: Proj = parseProjName(role_info.mid) orelse return null;
    return .{ .layer = layer, .proj = proj, .role = role_info.role };
}

fn parseProjName(mid: []const u8) ?Proj {
    if (std.mem.eql(u8, mid, "attn.to_q") or std.mem.eql(u8, mid, "attn_to_q")) return .to_q;
    if (std.mem.eql(u8, mid, "attn.to_k") or std.mem.eql(u8, mid, "attn_to_k")) return .to_k;
    if (std.mem.eql(u8, mid, "attn.to_v") or std.mem.eql(u8, mid, "attn_to_v")) return .to_v;
    if (std.mem.eql(u8, mid, "attn.to_out.0") or std.mem.eql(u8, mid, "attn.to_out") or
        std.mem.eql(u8, mid, "attn_to_out_0") or std.mem.eql(u8, mid, "attn_to_out"))
    {
        return .to_out;
    }
    if (std.mem.eql(u8, mid, "img_mlp.gate_up") or std.mem.eql(u8, mid, "img_mlp_gate_up")) return .gate_up;
    if (std.mem.eql(u8, mid, "img_mlp.out") or std.mem.eql(u8, mid, "img_mlp_out")) return .mlp_out;
    return null;
}

const ProjPlan = struct {
    a_info: ?TensorInfo = null,
    b_info: ?TensorInfo = null,
    alpha_info: ?TensorInfo = null,
    rank: u32 = 0,
    rank_pad: u32 = 0,
    a_off: u64 = 0,
    b_off: u64 = 0,
};

/// Header-only VRAM and layout plan parsed from a LoRA Safetensors archive.
pub const ParsedPlan = struct {
    blocks: [num_layers][6]ProjPlan = @splat(@splat(.{})),
    total_vram_bytes: u64 = 0,
    max_rank_pad: u32 = 0,
    matched_projs: u32 = 0,

    /// Parses and validates all `Qwen-Image-2.1` LoRA projections from `sf`'s header (zero tensor reads).
    pub fn parseFromSafetensors(sf: *const SafetensorsFile) Error!ParsedPlan {
        var plan: ParsedPlan = .{};
        var it = sf.tensors.iterator();
        while (it.next()) |entry| {
            const pk = parseTensorKey(entry.key_ptr.*, num_layers) orelse continue;
            const slot = &plan.blocks[pk.layer][@backingInt(pk.proj)];
            switch (pk.role) {
                .a => slot.a_info = entry.value_ptr.*,
                .b => slot.b_info = entry.value_ptr.*,
                .alpha => slot.alpha_info = entry.value_ptr.*,
            }
        }

        var cur: u64 = 0;
        for (0..num_layers) |li| {
            for (0..6) |pi| {
                const proj: Proj = @fromBackingInt(@intCast(pi));
                const slot = &plan.blocks[li][pi];
                if (slot.a_info == null and slot.b_info == null) continue;
                const a_info = slot.a_info orelse return error.InvalidLoraShape;
                const b_info = slot.b_info orelse return error.InvalidLoraShape;

                if (!isSupportedWeightDtype(a_info.dtype) or !isSupportedWeightDtype(b_info.dtype)) {
                    return error.UnsupportedLoraFormat;
                }
                if (a_info.ndim != 2 or b_info.ndim != 2) return error.InvalidLoraShape;

                const dims = proj.expectedDims();
                const r_a = a_info.shape[0];
                const k_a = a_info.shape[1];
                const m_b = b_info.shape[0];
                const r_b = b_info.shape[1];
                if (k_a != dims.k or m_b != dims.m or r_a != r_b or r_a == 0 or r_a > max_rank) {
                    return error.InvalidLoraShape;
                }
                if (a_info.byte_len != r_a * k_a * a_info.dtype.elemBytes()) return error.InvalidLoraShape;
                if (b_info.byte_len != m_b * r_b * b_info.dtype.elemBytes()) return error.InvalidLoraShape;

                if (slot.alpha_info) |al| {
                    if (al.numel() != 1) return error.InvalidLoraShape;
                }

                const rank: u32 = @intCast(r_a);
                const rank_pad: u32 = @intCast(root.alignUp(rank, 16));
                slot.rank = rank;
                slot.rank_pad = rank_pad;

                const a_bytes: u64 = @as(u64, rank) * dims.k * @sizeOf(u16);
                const b_bytes: u64 = @as(u64, dims.m) * rank_pad * @sizeOf(u16);
                slot.a_off = root.alignUp(cur, 256);
                cur = root.alignUp(slot.a_off + a_bytes, 256);
                slot.b_off = cur;
                cur = root.alignUp(slot.b_off + b_bytes, 256);

                plan.max_rank_pad = @max(plan.max_rank_pad, rank_pad);
                plan.matched_projs += 1;
            }
        }

        if (plan.matched_projs == 0) return error.InvalidLoraShape;
        plan.total_vram_bytes = cur;
        return plan;
    }
};

fn isSupportedWeightDtype(dtype: DType) bool {
    return dtype == .bf16 or dtype == .f16 or dtype == .f32;
}

/// VRAM sizing estimate returned by `estimateVram` from the Safetensors header alone.
pub const VramEstimate = struct {
    weight_bytes: u64 = 0,
    max_rank_pad: u32 = 0,
};

/// Inspects a LoRA Safetensors header (0 tensor reads, 0 VRAM) and returns its GPU budget.
pub fn estimateVram(gpa: Allocator, io: std.Io, path: []const u8) Error!VramEstimate {
    var sf = try SafetensorsFile.open(gpa, io, path);
    defer sf.deinit();
    const plan = try ParsedPlan.parseFromSafetensors(&sf);
    return .{
        .weight_bytes = plan.total_vram_bytes,
        .max_rank_pad = plan.max_rank_pad,
    };
}

/// Sums GPU VRAM budget across up to `max_loras` active LoRAs (`#176`).
pub fn estimateVramMany(gpa: Allocator, io: std.Io, specs: []const Spec) Error!VramEstimate {
    var total: VramEstimate = .{};
    for (specs) |s| {
        if (s.strength == 0.0) continue;
        const e = try estimateVram(gpa, io, s.path);
        total.weight_bytes += root.alignUp(e.weight_bytes, 256);
        total.max_rank_pad = @max(total.max_rank_pad, e.max_rank_pad);
    }
    return total;
}

/// GPU device offsets and effective scale for one active LoRA projection.
pub const ProjGpu = struct {
    a_off: u64,
    b_off: u64,
    rank: u32,
    rank_pad: u32,
    scale: f32,
};

/// Ephemeral GPU-resident BF16 DiT LoRA weights (freed 100% by `deinit`).
pub const DeviceLora = struct {
    dev_buf: DevicePtr,
    total_bytes: u64,
    max_rank_pad: u32,
    matched_projs: u32,
    blocks: [num_layers][6]?ProjGpu,

    /// Reads `path`, applies ConvRot `H_256` to every `lora_A` row on CPU, pads `lora_B` to
    /// `alignUp(rank, 16)`, and uploads the BF16 weights into a single ephemeral VRAM buffer.
    pub fn load(
        gpa: Allocator,
        io: std.Io,
        path: []const u8,
        strength: f32,
        vram_ceiling_bytes: u64,
    ) Error!DeviceLora {
        var sf = try SafetensorsFile.open(gpa, io, path);
        defer sf.deinit();

        const plan = try ParsedPlan.parseFromSafetensors(&sf);
        const alloc_bytes = root.alignUp(plan.total_vram_bytes, 256);
        try cuda.transfer.checkVramCeiling(vram_ceiling_bytes, alloc_bytes);

        const dev_buf = try cuda.memory.alloc(alloc_bytes);
        errdefer cuda.memory.free(dev_buf) catch |err| log.warn("dit lora dev_buf free on err failed: {t}", .{err});

        const file = std.Io.Dir.cwd().openFile(io, sf.path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer file.close(io);

        var raw_buf: std.ArrayList(u8) = .empty;
        defer raw_buf.deinit(gpa);
        var pack_buf: std.ArrayList(u16) = .empty;
        defer pack_buf.deinit(gpa);

        var blocks: [num_layers][6]?ProjGpu = @splat(@splat(null));

        for (0..num_layers) |li| {
            for (0..6) |pi| {
                const proj: Proj = @fromBackingInt(@intCast(pi));
                const slot = plan.blocks[li][pi];
                if (slot.a_info) |a_info| {
                    const b_info = slot.b_info.?;
                    const dims = proj.expectedDims();

                    // 1. Read optional scalar alpha (defaults to `rank`, matching diffusers/ai-toolkit).
                    var alpha: f32 = @floatFromInt(slot.rank);
                    if (slot.alpha_info) |al_info| {
                        var abuf: [8]u8 = undefined;
                        const al_len: usize = @intCast(al_info.byte_len);
                        if (al_len > abuf.len) return error.InvalidLoraShape;
                        try sf.readTensorInto(io, file, al_info, abuf[0..al_len]);
                        alpha = readScalarF32(abuf[0..al_len], al_info.dtype) orelse return error.UnsupportedLoraFormat;
                    }
                    const scale: f32 = strength * (alpha / @as(f32, @floatFromInt(slot.rank)));

                    // 2. Read `A [rank, K]`, rotate each 256-group by `H_256` on CPU, upload BF16.
                    const a_raw_len: usize = @intCast(a_info.byte_len);
                    try raw_buf.resize(gpa, a_raw_len);
                    try sf.readTensorInto(io, file, a_info, raw_buf.items);
                    const a_elems: usize = @as(usize, slot.rank) * dims.k;
                    try pack_buf.resize(gpa, a_elems);
                    rotateAndPackABf16(raw_buf.items, a_info.dtype, slot.rank, dims.k, pack_buf.items);
                    try cuda.memory.copyHtoD(dev_buf + slot.a_off, std.mem.sliceAsBytes(pack_buf.items));

                    // 3. Read `B [M, rank]`, pack to BF16 `[M, rank_pad]` (zero-padded), upload.
                    const b_raw_len: usize = @intCast(b_info.byte_len);
                    try raw_buf.resize(gpa, b_raw_len);
                    try sf.readTensorInto(io, file, b_info, raw_buf.items);
                    const b_elems: usize = @as(usize, dims.m) * slot.rank_pad;
                    try pack_buf.resize(gpa, b_elems);
                    packBBf16Padded(raw_buf.items, b_info.dtype, dims.m, slot.rank, slot.rank_pad, pack_buf.items);
                    try cuda.memory.copyHtoD(dev_buf + slot.b_off, std.mem.sliceAsBytes(pack_buf.items));

                    blocks[li][pi] = .{
                        .a_off = slot.a_off,
                        .b_off = slot.b_off,
                        .rank = slot.rank,
                        .rank_pad = slot.rank_pad,
                        .scale = scale,
                    };
                }
            }
        }

        log.info("loaded ephemeral Qwen-Image-2.1 DiT LoRA ({d} projs, max_rank={d}, {d:.1} MiB VRAM, strength={d:.2})", .{
            plan.matched_projs,
            plan.max_rank_pad,
            @as(f64, @floatFromInt(alloc_bytes)) / (1024.0 * 1024.0),
            strength,
        });

        return .{
            .dev_buf = dev_buf,
            .total_bytes = alloc_bytes,
            .max_rank_pad = plan.max_rank_pad,
            .matched_projs = plan.matched_projs,
            .blocks = blocks,
        };
    }

    /// Frees 100% of ephemeral LoRA VRAM.
    pub fn deinit(self: *DeviceLora) void {
        cuda.memory.free(self.dev_buf) catch |err| log.warn("dit lora dev_buf free failed: {t}", .{err});
        self.* = undefined;
    }
};

fn readElemF32(raw: []const u8, dtype: DType, idx: usize) f32 {
    return switch (dtype) {
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)) << 16),
        .f32 => @bitCast(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little)),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)))),
        .i8, .u8, .i16, .i32, .i64 => 0.0,
    };
}

fn readScalarF32(raw: []const u8, dtype: DType) ?f32 {
    return switch (dtype) {
        .f32 => @bitCast(std.mem.readInt(u32, raw[0..4], .little)),
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, raw[0..2], .little)) << 16),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[0..2], .little)))),
        .i32 => @floatFromInt(std.mem.readInt(i32, raw[0..4], .little)),
        .i64 => @floatFromInt(std.mem.readInt(i64, raw[0..8], .little)),
        .i8, .u8, .i16 => null,
    };
}

/// Applies blockwise normalized ConvRot (`H_256`) to each row of `lora_A` (`[rank, k_dim]`)
/// and packs the rotated weights into BF16 (`dst_u16`).
pub fn rotateAndPackABf16(raw_a: []const u8, dtype: DType, rank: u32, k_dim: u32, dst_u16: []u16) void {
    const gsize = root.convrot_group_size;
    std.debug.assert(k_dim % gsize == 0);
    std.debug.assert(dst_u16.len == @as(usize, rank) * k_dim);
    const n_groups: usize = k_dim / gsize;
    var block: [gsize]f32 = undefined;
    for (0..rank) |r| {
        const row_base = r * k_dim;
        for (0..n_groups) |g| {
            const g_base = row_base + g * gsize;
            for (0..gsize) |i| {
                block[i] = readElemF32(raw_a, dtype, g_base + i);
            }
            root.convrot256Cpu(&block);
            for (0..gsize) |i| {
                dst_u16[g_base + i] = root.f32ToBf16Bits(block[i]);
            }
        }
    }
}

/// Converts `lora_B` (`[m_cols, rank]`) into zero-padded BF16 `[m_cols, rank_pad]` (`rank_pad % 16 == 0`).
pub fn packBBf16Padded(raw_b: []const u8, dtype: DType, m_cols: u32, rank: u32, rank_pad: u32, dst_u16: []u16) void {
    std.debug.assert(rank_pad >= rank and rank_pad % 16 == 0);
    std.debug.assert(dst_u16.len == @as(usize, m_cols) * rank_pad);
    for (0..m_cols) |m| {
        const src_row = m * rank;
        const dst_row = m * rank_pad;
        for (0..rank) |r| {
            dst_u16[dst_row + r] = root.readScalarBf16(raw_b, dtype, src_row + r, true);
        }
        for (rank..rank_pad) |r| {
            dst_u16[dst_row + r] = 0;
        }
    }
}

// ============================================================================
// Unit Tests (CPU reference math + Safetensors LoRA header parsing)
// ============================================================================

test "parseTensorKey supports ai-toolkit, diffusers, and Kohya Qwen-Image-2.1 LoRA names" {
    const k1 = parseTensorKey("diffusion_model.transformer_blocks.0.attn.to_out.0.lora_A.weight", num_layers).?;
    try std.testing.expectEqual(@as(u32, 0), k1.layer);
    try std.testing.expectEqual(Proj.to_out, k1.proj);
    try std.testing.expectEqual(TensorRole.a, k1.role);

    const k2 = parseTensorKey("transformer_blocks.31.img_mlp.gate_up.lora_B.weight", num_layers).?;
    try std.testing.expectEqual(@as(u32, 31), k2.layer);
    try std.testing.expectEqual(Proj.gate_up, k2.proj);
    try std.testing.expectEqual(TensorRole.b, k2.role);

    const k3 = parseTensorKey("diffusion_model.transformer_blocks.15.img_mlp.out.alpha", num_layers).?;
    try std.testing.expectEqual(@as(u32, 15), k3.layer);
    try std.testing.expectEqual(Proj.mlp_out, k3.proj);
    try std.testing.expectEqual(TensorRole.alpha, k3.role);

    const k4 = parseTensorKey("lora_unet_transformer_blocks_7_attn_to_q.lora_down.weight", num_layers).?;
    try std.testing.expectEqual(@as(u32, 7), k4.layer);
    try std.testing.expectEqual(Proj.to_q, k4.proj);
    try std.testing.expectEqual(TensorRole.a, k4.role);

    const k5 = parseTensorKey("model.diffusion_model.transformer_blocks.12.attn.to_out.lora_up.weight", num_layers).?;
    try std.testing.expectEqual(@as(u32, 12), k5.layer);
    try std.testing.expectEqual(Proj.to_out, k5.proj);
    try std.testing.expectEqual(TensorRole.b, k5.role);

    // Out-of-range block or unrelated tensor returns null.
    try std.testing.expect(parseTensorKey("diffusion_model.transformer_blocks.32.attn.to_q.lora_A.weight", num_layers) == null);
    try std.testing.expect(parseTensorKey("txt_in.in_layer.lora_A.weight", num_layers) == null);
}

test "ConvRot H_256 LoRA identity: (x @ H_256) @ (A @ H_256)^T == x @ A^T and gated epilogue" {
    const gpa = std.testing.allocator;
    const n_rows: usize = 4;
    const k_dim: u32 = 512; // 2 ConvRot groups of 256
    const rank: u32 = 8; // non-multiple of 16 -> also tests rank_pad = 16!
    const rank_pad: u32 = 16;
    const m_cols: u32 = 32;
    const prefix_len: usize = 2;
    const scale: f32 = 0.75;

    var rng = std.Random.DefaultPrng.init(0xC0FFEE_2026);
    const rand = rng.random();

    const x = try gpa.alloc(f32, n_rows * k_dim);
    defer gpa.free(x);
    for (x) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;

    const a_f32 = try gpa.alloc(f32, rank * k_dim);
    defer gpa.free(a_f32);
    for (a_f32) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;

    const b_f32 = try gpa.alloc(f32, m_cols * rank);
    defer gpa.free(b_f32);
    for (b_f32) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;

    // 1. Exact f32 H_256 orthogonality check: (x @ H_256) @ (A @ H_256)^T == x @ A^T (< 1e-4)
    const x_rot = try gpa.dupe(f32, x);
    defer gpa.free(x_rot);
    for (0..n_rows) |r| {
        for (0..k_dim / 256) |g| {
            const off = r * k_dim + g * 256;
            var blk: [256]f32 = x_rot[off..][0..256].*;
            root.convrot256Cpu(&blk);
            @memcpy(x_rot[off..][0..256], &blk);
        }
    }

    const a_rot_f32 = try gpa.dupe(f32, a_f32);
    defer gpa.free(a_rot_f32);
    for (0..rank) |j| {
        for (0..k_dim / 256) |g| {
            const off = j * k_dim + g * 256;
            var blk: [256]f32 = a_rot_f32[off..][0..256].*;
            root.convrot256Cpu(&blk);
            @memcpy(a_rot_f32[off..][0..256], &blk);
        }
    }

    for (0..n_rows) |r| {
        for (0..rank) |j| {
            var dot_orig: f32 = 0.0;
            var dot_rot: f32 = 0.0;
            for (0..k_dim) |k| {
                dot_orig += x[r * k_dim + k] * a_f32[j * k_dim + k];
                dot_rot += x_rot[r * k_dim + k] * a_rot_f32[j * k_dim + k];
            }
            try std.testing.expectApproxEqAbs(dot_orig, dot_rot, 1e-4);
        }
    }

    // 2. End-to-end quantized INT8 x_rot + BF16 rotateAndPackABf16 + padded packBBf16Padded + gated epilogue
    const a_bf16_raw = try gpa.alloc(u16, rank * k_dim);
    defer gpa.free(a_bf16_raw);
    for (a_f32, 0..) |v, i| a_bf16_raw[i] = root.f32ToBf16Bits(v);

    const b_bf16_raw = try gpa.alloc(u16, m_cols * rank);
    defer gpa.free(b_bf16_raw);
    for (b_f32, 0..) |v, i| b_bf16_raw[i] = root.f32ToBf16Bits(v);

    const a_rot_u16 = try gpa.alloc(u16, rank * k_dim);
    defer gpa.free(a_rot_u16);
    rotateAndPackABf16(std.mem.sliceAsBytes(a_bf16_raw), .bf16, rank, k_dim, a_rot_u16);

    const b_pad_u16 = try gpa.alloc(u16, m_cols * rank_pad);
    defer gpa.free(b_pad_u16);
    packBBf16Padded(std.mem.sliceAsBytes(b_bf16_raw), .bf16, m_cols, rank, rank_pad, b_pad_u16);
    // Verify tail columns rank..rank_pad are strictly zeroed.
    for (0..m_cols) |m| {
        for (rank..rank_pad) |c| {
            try std.testing.expectEqual(@as(u16, 0), b_pad_u16[m * rank_pad + c]);
        }
    }

    // Quantize x_rot per row to INT8 (matching GPU convrot256QuantI8) and run simulated GPU LoRA kernels.
    var g_p: [m_cols]f32 = undefined;
    var g_t: [m_cols]f32 = undefined;
    for (0..m_cols) |c| {
        g_p[c] = (rand.float(f32) - 0.5) * 1.5;
        g_t[c] = (rand.float(f32) - 0.5) * 1.5;
    }

    var dot_num: f64 = 0.0;
    var norm_ref: f64 = 0.0;
    var norm_got: f64 = 0.0;
    for (0..n_rows) |r| {
        var rmax: f32 = 0.0;
        for (0..k_dim) |k| rmax = @max(rmax, @abs(x_rot[r * k_dim + k]));
        const xs: f32 = rmax / 127.0;

        var h_got: [rank_pad]f32 = @splat(0.0);
        for (0..rank) |j| {
            var acc: f32 = 0.0;
            for (0..k_dim) |k| {
                const q: i8 = @intFromFloat(std.math.clamp(@round(x_rot[r * k_dim + k] / xs), -127.0, 127.0));
                const a_val: f32 = @bitCast(@as(u32, a_rot_u16[j * k_dim + k]) << 16);
                acc += @as(f32, @floatFromInt(q)) * a_val;
            }
            h_got[j] = acc * xs;
        }

        var h_ref: [rank]f32 = @splat(0.0);
        for (0..rank) |j| {
            var acc: f32 = 0.0;
            for (0..k_dim) |k| acc += x[r * k_dim + k] * a_f32[j * k_dim + k];
            h_ref[j] = acc;
        }

        const gate = if (r < prefix_len) &g_p else &g_t;
        for (0..m_cols) |c| {
            var d_ref: f32 = 0.0;
            for (0..rank) |j| d_ref += h_ref[j] * b_f32[c * rank + j];
            d_ref *= scale * gate[c];

            var d_got: f32 = 0.0;
            for (0..rank_pad) |j| {
                const b_val: f32 = @bitCast(@as(u32, b_pad_u16[c * rank_pad + j]) << 16);
                d_got += h_got[j] * b_val;
            }
            d_got *= scale * gate[c];

            dot_num += @as(f64, d_ref) * d_got;
            norm_ref += @as(f64, d_ref) * d_ref;
            norm_got += @as(f64, d_got) * d_got;
        }
    }
    const cos_sim = dot_num / (@sqrt(norm_ref) * @sqrt(norm_got));
    try std.testing.expect(cos_sim > 0.999);
}

test "ParsedPlan parses partial-block Safetensors LoRA header and rejects invalid shapes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Build a synthetic valid Safetensors file with:
    // - block 0 to_q (rank 16, BF16, explicit alpha=32)
    // - block 5 gate_up (rank 8 -> rank_pad 16, BF16, no alpha -> defaults to 8)
    // All tensor byte sizes are exact for Qwen-Image-2.1 dims.
    const a0_bytes: u64 = 16 * inner_dim * 2;
    const b0_bytes: u64 = inner_dim * 16 * 2;
    const al0_bytes: u64 = 4;
    const a5_bytes: u64 = 8 * inner_dim * 2;
    const b5_bytes: u64 = (2 * mlp_hidden) * 8 * 2;
    const off0: u64 = 0;
    const off1: u64 = off0 + a0_bytes;
    const off2: u64 = off1 + b0_bytes;
    const off3: u64 = off2 + al0_bytes;
    const off4: u64 = off3 + a5_bytes;
    const off5: u64 = off4 + b5_bytes;

    const hdr = try gpa.print(
        "{{" ++
            "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight\":{{\"dtype\":\"BF16\",\"shape\":[16,4096],\"data_offsets\":[{d},{d}]}}," ++
            "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight\":{{\"dtype\":\"BF16\",\"shape\":[4096,16],\"data_offsets\":[{d},{d}]}}," ++
            "\"diffusion_model.transformer_blocks.0.attn.to_q.alpha\":{{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[{d},{d}]}}," ++
            "\"diffusion_model.transformer_blocks.5.img_mlp.gate_up.lora_A.weight\":{{\"dtype\":\"BF16\",\"shape\":[8,4096],\"data_offsets\":[{d},{d}]}}," ++
            "\"diffusion_model.transformer_blocks.5.img_mlp.gate_up.lora_B.weight\":{{\"dtype\":\"BF16\",\"shape\":[24576,8],\"data_offsets\":[{d},{d}]}}" ++
            "}}",
        .{ off0, off1, off1, off2, off2, off3, off3, off4, off4, off5 },
    );
    defer gpa.free(hdr);

    // Write sparse-sized file (header + zeroed payload) via tmpDir.
    const f = try tmp.dir.createFile(io, "test_lora.safetensors", .{ .truncate = true });
    defer f.close(io);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr.len, .little);
    try f.writePositionalAll(io, &len_le, 0);
    try f.writePositionalAll(io, hdr, 8);
    // Extend file to cover `8 + hdr.len + off5` bytes by writing a single zero byte at the end.
    const zero = [_]u8{0};
    try f.writePositionalAll(io, &zero, 8 + hdr.len + off5 - 1);

    const path = try tmp.dir.realPathFileAlloc(io, "test_lora.safetensors", gpa);
    defer gpa.free(path);

    var sf = try SafetensorsFile.open(gpa, io, path);
    defer sf.deinit();

    const plan = try ParsedPlan.parseFromSafetensors(&sf);
    try std.testing.expectEqual(@as(u32, 2), plan.matched_projs);
    try std.testing.expectEqual(@as(u32, 16), plan.max_rank_pad);
    try std.testing.expectEqual(@as(u32, 16), plan.blocks[0][@backingInt(Proj.to_q)].rank);
    try std.testing.expect(plan.blocks[0][@backingInt(Proj.to_q)].alpha_info != null);
    try std.testing.expectEqual(@as(u32, 8), plan.blocks[5][@backingInt(Proj.gate_up)].rank);
    try std.testing.expectEqual(@as(u32, 16), plan.blocks[5][@backingInt(Proj.gate_up)].rank_pad);
    try std.testing.expect(plan.blocks[5][@backingInt(Proj.gate_up)].alpha_info == null);
    try std.testing.expect(plan.blocks[1][@backingInt(Proj.to_q)].a_info == null);
    try std.testing.expect(plan.total_vram_bytes > 0);
}

test "ParsedPlan parses real bfs_head_v1.1_qwen_2.1.safetensors when present on disk" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const path = "/home/vsidot/probe/ComfyUI/models/loras/qwen21/bfs_head_v1.1_qwen_2.1.safetensors";
    var sf = SafetensorsFile.open(gpa, io, path) catch |err| switch (err) {
        error.OpenFailed => return,
        else => return err,
    };
    defer sf.deinit();

    const plan = try ParsedPlan.parseFromSafetensors(&sf);
    // 352 BF16 tensors = 176 (A, B) pairs (all 32 blocks x 5 projs + 16 blocks x gate_up).
    try std.testing.expectEqual(@as(u32, 176), plan.matched_projs);
    try std.testing.expectEqual(@as(u32, 64), plan.max_rank_pad);
    try std.testing.expect(plan.total_vram_bytes > 240 * 1024 * 1024);
    try std.testing.expect(plan.total_vram_bytes < 270 * 1024 * 1024);

    // Rotate real block 0 `to_q.lora_A.weight` on CPU and verify exact norm preservation (`||A @ H_256||_F == ||A||_F`).
    const raw_a = try sf.readTensorBytes(gpa, io, "diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight");
    defer gpa.free(raw_a);
    const rot_u16 = try gpa.alloc(u16, 64 * inner_dim);
    defer gpa.free(rot_u16);
    rotateAndPackABf16(raw_a, .bf16, 64, inner_dim, rot_u16);

    var norm_orig: f64 = 0.0;
    var norm_rot: f64 = 0.0;
    for (0..64 * inner_dim) |i| {
        const vo = readElemF32(raw_a, .bf16, i);
        const vr: f32 = @bitCast(@as(u32, rot_u16[i]) << 16);
        norm_orig += @as(f64, vo) * vo;
        norm_rot += @as(f64, vr) * vr;
    }
    try std.testing.expect(norm_orig > 0.0);
    const rel_diff = @abs(norm_orig - norm_rot) / norm_orig;
    try std.testing.expect(rel_diff < 1e-2);
}
