//! Ephemeral BF16 DiT LoRA & LyCORIS LoKr loader and ConvRot (`H_256`) weight preprocessor
//! shared by `Qwen-Image-2.1` and `Ideogram 4.6` (`0 MiB` VRAM at rest, `#176`, `#186`).
//!
//! - **LoRA (`lora_A`/`lora_B`, `lora_down`/`lora_up`)**: because both DiTs quantize linear
//!   activations in orthogonal ConvRot `H_256` space (`H_256^T = H_256`, `H_256^2 = I`), each
//!   down-projection `A` (`[r, K]`) is rotated on CPU at load time (`A_rot = A @ H_256`) so
//!   `ditLoraDownI8Bf16` reads the existing `(xq_dev, xs_dev)` buffers directly with zero extra
//!   activation traffic.
//! - **LoKr (`lokr_w1` + `lokr_w2` full-matrix or factorized `lokr_w1_a/b`, `lokr_w2_a/b`)**:
//!   applied factorized via `T[N*q1, p2] = x[N*q1, q2] @ w2^T` (`launchBf16Gemm`) followed by
//!   `ditLokrContractAdd` without ever materializing the `p1*q1`-times larger dense Kronecker matrix.

const std = @import("std");
const log = std.log.scoped(.image_gen);
const cuda = @import("cuda");
const weights = @import("weights");
const root = @import("root.zig");
/// Shared multi-architecture LoRA + LoKr key parser and Kronecker packer (`#186`).
pub const lokr = @import("lora_lokr.zig");

const Allocator = std.mem.Allocator;
const DevicePtr = cuda.DevicePtr;
const SafetensorsFile = weights.safetensors.SafetensorsFile;
const TensorInfo = weights.safetensors.TensorInfo;
const DType = weights.safetensors.DType;

/// Re-exported target architecture selector (`qwen21` / `ideogram46`, `#186`).
pub const TargetModel = lokr.TargetModel;
/// Re-exported `Ideogram 4.6` block projection enum (`#186`).
pub const IdeogramProj = lokr.IdeogramProj;
/// Re-exported per-projection adapter kind (`lora` / `lokr_full` / `lokr_factor`, `#186`).
pub const AdapterKind = lokr.AdapterKind;

/// Number of transformer blocks in `Qwen-Image-2.1`.
pub const num_layers: u32 = 32;
/// Maximum transformer blocks across supported DiT architectures (`Ideogram 4.6` = 34).
pub const max_layers: usize = lokr.max_layers;
/// Hidden dimension (`32 * 128`) of `Qwen-Image-2.1`.
pub const inner_dim: u32 = 4096;
/// SwiGLU MLP intermediate dimension (`3 * 4096`) of `Qwen-Image-2.1`.
pub const mlp_hidden: u32 = 12288;
/// Maximum supported LoRA rank.
pub const max_rank: u32 = lokr.max_rank;
/// Maximum simultaneous LoRA/LoKr adapters per image request (`#176`).
pub const max_loras: usize = 4;

/// Runtime adapter attachment specification passed into `loadSessionWithLoras`.
pub const Spec = struct {
    path: []const u8,
    strength: f32 = 1.0,
};

/// Diagnostic compatibility summary parsed from a Safetensors LoRA/LoKr header (`#176`, `#186`).
pub const HeaderSummary = struct {
    compatible: bool = false,
    compatible_qwen21: bool = false,
    compatible_ideogram46: bool = false,
    is_lokr: bool = false,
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

    /// Returns `true` when this adapter is compatible with the backend `family` string.
    pub fn isCompatibleWithFamily(self: *const HeaderSummary, family: []const u8) bool {
        if (std.ascii.eqlIgnoreCase(family, TargetModel.qwen21.familyName())) return self.compatible_qwen21;
        if (std.ascii.eqlIgnoreCase(family, TargetModel.ideogram46.familyName())) return self.compatible_ideogram46;
        return false;
    }
};

/// Inspects an already-opened Safetensors LoRA/LoKr header (`0` tensor reads, `0` VRAM) and reports
/// compatibility with `Qwen-Image-2.1` and `Ideogram 4.6`, rank, VRAM budget, and mismatch reason (`#176`, `#186`).
pub fn inspectSafetensorsHeader(sf: *const SafetensorsFile) HeaderSummary {
    var out: HeaderSummary = .{};
    if (ParsedPlan.parseFromSafetensorsFor(sf, .qwen21) catch null) |plan| {
        out.compatible = true;
        out.compatible_qwen21 = true;
        out.is_lokr = plan.has_lokr;
        out.vram_bytes = plan.total_vram_bytes;
        out.detected_layers = TargetModel.qwen21.numLayers();
        out.detected_dim = inner_dim;
        out.rank = plan.maxReportedRank();
        return out;
    }
    if (ParsedPlan.parseFromSafetensorsFor(sf, .ideogram46) catch null) |plan| {
        out.compatible = true;
        out.compatible_ideogram46 = true;
        out.is_lokr = plan.has_lokr;
        out.vram_bytes = plan.total_vram_bytes;
        out.detected_layers = TargetModel.ideogram46.numLayers();
        out.detected_dim = 4608;
        out.rank = plan.maxReportedRank();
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
            "no compatible Qwen-Image-2.1 or Ideogram 4.6 DiT LoRA/LoKr tensors found",
            .{},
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

/// Canonically sorts active (`strength != 0`) adapter specs by `(path, strength)` so
/// multi-LoRA/LoKr application is bit-for-bit order-independent (`A + B == B + A`, `#176`).
pub fn canonicalizeSpecs(specs: []const Spec, out_buf: *[max_loras]Spec) Error![]const Spec {
    if (specs.len > max_loras) return error.InvalidLoraShape;
    var n: usize = 0;
    for (specs) |s| {
        if (s.strength == 0.0) continue;
        out_buf[n] = s;
        n += 1;
    }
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

/// Errors returned while parsing, rotating, or uploading a DiT LoRA / LoKr adapter.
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
        return TargetModel.qwen21.expectedDims(@backingInt(self));
    }
};

/// Backward-compatible tensor role alias for `Qwen-Image-2.1` LoRA tests.
pub const TensorRole = lokr.TensorRole;

/// Backward-compatible parsed `(layer, proj, role)` descriptor for `Qwen-Image-2.1`.
pub const ParsedKey = struct {
    layer: u32,
    proj: Proj,
    role: TensorRole,
};

/// Parses standard `Qwen-Image-2.1` LoRA / LoKr tensor keys (kept for existing callers/tests).
pub fn parseTensorKey(name: []const u8, max_layers_arg: u32) ?ParsedKey {
    const pk = lokr.parseTensorKey(name, .qwen21) orelse return null;
    if (pk.layer >= max_layers_arg) return null;
    return .{ .layer = pk.layer, .proj = @fromBackingInt(pk.proj_idx), .role = pk.role };
}

const ProjPlan = struct {
    kind: ?AdapterKind = null,
    a_info: ?TensorInfo = null,
    b_info: ?TensorInfo = null,
    alpha_info: ?TensorInfo = null,
    lokr_w1: ?TensorInfo = null,
    lokr_w1_a: ?TensorInfo = null,
    lokr_w1_b: ?TensorInfo = null,
    lokr_w2: ?TensorInfo = null,
    lokr_w2_a: ?TensorInfo = null,
    lokr_w2_b: ?TensorInfo = null,
    rank: u32 = 0,
    rank_pad: u32 = 0,
    p1: u32 = 0,
    q1: u32 = 0,
    r1: u32 = 0,
    p2: u32 = 0,
    q2: u32 = 0,
    r2: u32 = 0,
    r2_pad: u32 = 0,
    off0: u64 = 0, // LoRA: a_off | LoKr: w1_f32_off
    off1: u64 = 0, // LoRA: b_off | LoKr full: w2_off | LoKr factor: w2_b_off
    off2: u64 = 0, // LoKr factor: w2_a_off
};

/// Header-only VRAM and layout plan parsed from a LoRA / LoKr Safetensors archive (`#186`).
pub const ParsedPlan = struct {
    target: TargetModel = .qwen21,
    blocks: [max_layers][6]ProjPlan = @splat(@splat(.{})),
    total_vram_bytes: u64 = 0,
    max_rank_pad: u32 = 0,
    max_lokr_t_elems: u32 = 0,
    max_lokr_single_t_elems: u32 = 0,
    max_lokr_h_elems: u32 = 0,
    max_lokr_single_h_elems: u32 = 0,
    has_lokr: bool = false,
    matched_projs: u32 = 0,

    /// Parses and validates all `Qwen-Image-2.1` LoRA/LoKr projections from `sf`'s header.
    pub fn parseFromSafetensors(sf: *const SafetensorsFile) Error!ParsedPlan {
        return parseFromSafetensorsFor(sf, .qwen21);
    }

    /// Parses and validates all `target` (`qwen21` or `ideogram46`) LoRA/LoKr projections from `sf`'s header (`#186`).
    pub fn parseFromSafetensorsFor(sf: *const SafetensorsFile, target: TargetModel) Error!ParsedPlan {
        var plan: ParsedPlan = .{ .target = target };
        var it = sf.tensors.iterator();
        while (it.next()) |entry| {
            const pk = lokr.parseTensorKey(entry.key_ptr.*, target) orelse continue;
            const slot = &plan.blocks[pk.layer][pk.proj_idx];
            switch (pk.role) {
                .a => slot.a_info = entry.value_ptr.*,
                .b => slot.b_info = entry.value_ptr.*,
                .alpha => slot.alpha_info = entry.value_ptr.*,
                .lokr_w1 => slot.lokr_w1 = entry.value_ptr.*,
                .lokr_w1_a => slot.lokr_w1_a = entry.value_ptr.*,
                .lokr_w1_b => slot.lokr_w1_b = entry.value_ptr.*,
                .lokr_w2 => slot.lokr_w2 = entry.value_ptr.*,
                .lokr_w2_a => slot.lokr_w2_a = entry.value_ptr.*,
                .lokr_w2_b => slot.lokr_w2_b = entry.value_ptr.*,
            }
        }

        const n_layers: usize = target.numLayers();
        var cur: u64 = 0;
        for (0..n_layers) |li| {
            for (0..6) |pi| {
                const proj_idx: u3 = @intCast(pi);
                const slot = &plan.blocks[li][pi];
                const has_lora = slot.a_info != null or slot.b_info != null;
                const has_lokr_any = slot.lokr_w1 != null or slot.lokr_w1_a != null or slot.lokr_w1_b != null or
                    slot.lokr_w2 != null or slot.lokr_w2_a != null or slot.lokr_w2_b != null;
                if (!has_lora and !has_lokr_any) continue;
                if (has_lora and has_lokr_any) return error.InvalidLoraShape;

                if (slot.alpha_info) |al| {
                    if (al.numel() != 1) return error.InvalidLoraShape;
                }
                const dims = target.expectedDims(proj_idx);

                if (has_lora) {
                    const a_info = slot.a_info orelse return error.InvalidLoraShape;
                    const b_info = slot.b_info orelse return error.InvalidLoraShape;
                    if (!lokr.isSupportedWeightDtype(a_info.dtype) or !lokr.isSupportedWeightDtype(b_info.dtype)) {
                        return error.UnsupportedLoraFormat;
                    }
                    if (a_info.ndim != 2 or b_info.ndim != 2) return error.InvalidLoraShape;
                    const r_a = a_info.shape[0];
                    const k_a = a_info.shape[1];
                    const m_b = b_info.shape[0];
                    const r_b = b_info.shape[1];
                    if (k_a != dims.k or m_b != dims.m or r_a != r_b or r_a == 0 or r_a > max_rank) {
                        return error.InvalidLoraShape;
                    }
                    if (a_info.byte_len != r_a * k_a * a_info.dtype.elemBytes()) return error.InvalidLoraShape;
                    if (b_info.byte_len != m_b * r_b * b_info.dtype.elemBytes()) return error.InvalidLoraShape;

                    const rank: u32 = @intCast(r_a);
                    const rank_pad: u32 = @intCast(root.alignUp(rank, 16));
                    slot.kind = .lora;
                    slot.rank = rank;
                    slot.rank_pad = rank_pad;

                    const a_bytes: u64 = @as(u64, rank) * dims.k * @sizeOf(u16);
                    const b_bytes: u64 = @as(u64, dims.m) * rank_pad * @sizeOf(u16);
                    slot.off0 = root.alignUp(cur, 256);
                    cur = root.alignUp(slot.off0 + a_bytes, 256);
                    slot.off1 = cur;
                    cur = root.alignUp(slot.off1 + b_bytes, 256);
                    plan.max_rank_pad = @max(plan.max_rank_pad, rank_pad);
                } else {
                    const ls = try lokr.validateLokrSlot(
                        slot.lokr_w1,
                        slot.lokr_w1_a,
                        slot.lokr_w1_b,
                        slot.lokr_w2,
                        slot.lokr_w2_a,
                        slot.lokr_w2_b,
                        dims.k,
                        dims.m,
                    );
                    slot.kind = ls.kind;
                    slot.p1 = ls.p1;
                    slot.q1 = ls.q1;
                    slot.r1 = ls.r1;
                    slot.p2 = ls.p2;
                    slot.q2 = ls.q2;
                    slot.r2 = ls.r2;
                    slot.r2_pad = ls.r2_pad;

                    const w1_bytes: u64 = @as(u64, ls.p1) * ls.q1 * @sizeOf(f32);
                    slot.off0 = root.alignUp(cur, 256);
                    cur = root.alignUp(slot.off0 + w1_bytes, 256);
                    if (ls.kind == .lokr_full) {
                        const w2_bytes: u64 = @as(u64, ls.p2) * ls.q2 * @sizeOf(u16);
                        slot.off1 = cur;
                        cur = root.alignUp(slot.off1 + w2_bytes, 256);
                    } else {
                        const w2b_bytes: u64 = @as(u64, ls.r2_pad) * ls.q2 * @sizeOf(u16);
                        const w2a_bytes: u64 = @as(u64, ls.p2) * ls.r2_pad * @sizeOf(u16);
                        slot.off1 = cur;
                        cur = root.alignUp(slot.off1 + w2b_bytes, 256);
                        slot.off2 = cur;
                        cur = root.alignUp(slot.off2 + w2a_bytes, 256);
                    }

                    const t_elems: u32 = ls.q1 * ls.p2;
                    const h_elems: u32 = ls.q1 * ls.r2_pad;
                    if (target.isSingleRowProj(proj_idx)) {
                        plan.max_lokr_single_t_elems = @max(plan.max_lokr_single_t_elems, t_elems);
                        plan.max_lokr_single_h_elems = @max(plan.max_lokr_single_h_elems, h_elems);
                    } else {
                        plan.max_lokr_t_elems = @max(plan.max_lokr_t_elems, t_elems);
                        plan.max_lokr_h_elems = @max(plan.max_lokr_h_elems, h_elems);
                    }
                    plan.has_lokr = true;
                }
                plan.matched_projs += 1;
            }
        }

        if (plan.matched_projs == 0) return error.InvalidLoraShape;
        plan.total_vram_bytes = cur;
        return plan;
    }

    fn maxReportedRank(self: *const ParsedPlan) u32 {
        var max_r: u32 = 0;
        for (0..self.target.numLayers()) |li| {
            for (0..6) |pi| {
                const s = self.blocks[li][pi];
                max_r = @max(max_r, @max(s.rank, s.r2));
            }
        }
        return max_r;
    }
};

/// VRAM sizing estimate returned by `estimateVram*` from the Safetensors header alone (`#186`).
pub const VramEstimate = struct {
    weight_bytes: u64 = 0,
    max_rank_pad: u32 = 0,
    max_lokr_t_elems: u32 = 0,
    max_lokr_single_t_elems: u32 = 0,
    max_lokr_h_elems: u32 = 0,
    max_lokr_single_h_elems: u32 = 0,
    has_lokr: bool = false,

    /// Required `lora_h` scratch bytes for `n_rows` tokens (`0` when neither LoRA nor factorized LoKr is active).
    pub fn hScratchBytes(self: VramEstimate, n_rows: u32) u64 {
        const per_row: u64 = @max(self.max_rank_pad, self.max_lokr_h_elems);
        const total_elems = @max(@as(u64, n_rows) * per_row, @as(u64, self.max_lokr_single_h_elems));
        return if (total_elems == 0) 0 else root.alignUp(total_elems * @sizeOf(f32), 256);
    }

    /// Required LoKr `T` scratch bytes for `n_rows` tokens (`0` when no LoKr is active).
    pub fn tScratchBytes(self: VramEstimate, n_rows: u32) u64 {
        const total_elems = @max(@as(u64, n_rows) * self.max_lokr_t_elems, @as(u64, self.max_lokr_single_t_elems));
        return if (total_elems == 0) 0 else root.alignUp(total_elems * @sizeOf(f32), 256);
    }
};

/// Inspects a `Qwen-Image-2.1` LoRA/LoKr header (`0` tensor reads, `0` VRAM) and returns its GPU budget.
pub fn estimateVram(gpa: Allocator, io: std.Io, path: []const u8) Error!VramEstimate {
    return estimateVramFor(gpa, io, .qwen21, path);
}

/// Inspects a `target` LoRA/LoKr header (`0` tensor reads, `0` VRAM) and returns its GPU budget (`#186`).
pub fn estimateVramFor(gpa: Allocator, io: std.Io, target: TargetModel, path: []const u8) Error!VramEstimate {
    var sf = try SafetensorsFile.open(gpa, io, path);
    defer sf.deinit();
    const plan = try ParsedPlan.parseFromSafetensorsFor(&sf, target);
    return .{
        .weight_bytes = plan.total_vram_bytes,
        .max_rank_pad = plan.max_rank_pad,
        .max_lokr_t_elems = plan.max_lokr_t_elems,
        .max_lokr_single_t_elems = plan.max_lokr_single_t_elems,
        .max_lokr_h_elems = plan.max_lokr_h_elems,
        .max_lokr_single_h_elems = plan.max_lokr_single_h_elems,
        .has_lokr = plan.has_lokr,
    };
}

/// Sums GPU VRAM budget across up to `max_loras` active `Qwen-Image-2.1` adapters (`#176`).
pub fn estimateVramMany(gpa: Allocator, io: std.Io, specs: []const Spec) Error!VramEstimate {
    return estimateVramManyFor(gpa, io, .qwen21, specs);
}

/// Sums GPU VRAM budget across up to `max_loras` active `target` adapters (`#186`).
pub fn estimateVramManyFor(gpa: Allocator, io: std.Io, target: TargetModel, specs: []const Spec) Error!VramEstimate {
    var total: VramEstimate = .{};
    for (specs) |s| {
        if (s.strength == 0.0) continue;
        const e = try estimateVramFor(gpa, io, target, s.path);
        total.weight_bytes += root.alignUp(e.weight_bytes, 256);
        total.max_rank_pad = @max(total.max_rank_pad, e.max_rank_pad);
        total.max_lokr_t_elems = @max(total.max_lokr_t_elems, e.max_lokr_t_elems);
        total.max_lokr_single_t_elems = @max(total.max_lokr_single_t_elems, e.max_lokr_single_t_elems);
        total.max_lokr_h_elems = @max(total.max_lokr_h_elems, e.max_lokr_h_elems);
        total.max_lokr_single_h_elems = @max(total.max_lokr_single_h_elems, e.max_lokr_single_h_elems);
        total.has_lokr = total.has_lokr or e.has_lokr;
    }
    return total;
}

/// GPU device offsets and effective scale for one active LoRA or LoKr projection (`#186`).
pub const ProjGpu = struct {
    kind: AdapterKind = .lora,
    off0: u64 = 0, // LoRA: a_off | LoKr: w1_f32_off
    off1: u64 = 0, // LoRA: b_off | LoKr full: w2_off | LoKr factor: w2_b_off
    off2: u64 = 0, // LoKr factor: w2_a_off
    rank: u32 = 0,
    rank_pad: u32 = 0,
    p1: u32 = 0,
    q1: u32 = 0,
    p2: u32 = 0,
    q2: u32 = 0,
    r2_pad: u32 = 0,
    scale: f32 = 1.0,
};

/// Ephemeral GPU-resident BF16 DiT LoRA / LoKr weights (freed 100% by `deinit`, `#186`).
pub const DeviceLora = struct {
    target: TargetModel,
    dev_buf: DevicePtr,
    total_bytes: u64,
    max_rank_pad: u32,
    max_lokr_t_elems: u32,
    max_lokr_single_t_elems: u32,
    max_lokr_h_elems: u32,
    max_lokr_single_h_elems: u32,
    has_lokr: bool,
    matched_projs: u32,
    blocks: [max_layers][6]?ProjGpu,

    /// Loads a `Qwen-Image-2.1` LoRA or LoKr into ephemeral VRAM (kept for backward compatibility).
    pub fn load(
        gpa: Allocator,
        io: std.Io,
        path: []const u8,
        strength: f32,
        vram_ceiling_bytes: u64,
    ) Error!DeviceLora {
        return loadFor(gpa, io, .qwen21, path, strength, vram_ceiling_bytes);
    }

    /// Reads `path` for `target`, preprocesses LoRA (`A @ H_256`) or LoKr (`w1_f32` + `w2` BF16),
    /// and uploads into a single ephemeral VRAM buffer (`#186`).
    pub fn loadFor(
        gpa: Allocator,
        io: std.Io,
        target: TargetModel,
        path: []const u8,
        strength: f32,
        vram_ceiling_bytes: u64,
    ) Error!DeviceLora {
        var sf = try SafetensorsFile.open(gpa, io, path);
        defer sf.deinit();

        const plan = try ParsedPlan.parseFromSafetensorsFor(&sf, target);
        const alloc_bytes = root.alignUp(plan.total_vram_bytes, 256);
        try cuda.transfer.checkVramCeiling(vram_ceiling_bytes, alloc_bytes);

        const dev_buf = try cuda.memory.alloc(alloc_bytes);
        errdefer cuda.memory.free(dev_buf) catch |err| log.warn("dit lora dev_buf free on err failed: {t}", .{err});

        const file = std.Io.Dir.cwd().openFile(io, sf.path, .{ .mode = .read_only }) catch return error.OpenFailed;
        defer file.close(io);

        var raw_buf: std.ArrayList(u8) = .empty;
        defer raw_buf.deinit(gpa);
        var raw_buf2: std.ArrayList(u8) = .empty;
        defer raw_buf2.deinit(gpa);
        var pack_buf: std.ArrayList(u16) = .empty;
        defer pack_buf.deinit(gpa);
        var w1_f32_buf: std.ArrayList(f32) = .empty;
        defer w1_f32_buf.deinit(gpa);

        var blocks: [max_layers][6]?ProjGpu = @splat(@splat(null));
        const n_layers: usize = target.numLayers();

        for (0..n_layers) |li| {
            for (0..6) |pi| {
                const proj_idx: u3 = @intCast(pi);
                const slot = plan.blocks[li][pi];
                const kind = slot.kind orelse continue;
                const dims = target.expectedDims(proj_idx);

                // Read optional scalar `alpha`.
                var alpha_opt: ?f32 = null;
                if (slot.alpha_info) |al_info| {
                    var abuf: [8]u8 = undefined;
                    const al_len: usize = @intCast(al_info.byte_len);
                    if (al_len > abuf.len) return error.InvalidLoraShape;
                    try sf.readTensorInto(io, file, al_info, abuf[0..al_len]);
                    alpha_opt = lokr.readScalarF32(abuf[0..al_len], al_info.dtype) orelse return error.UnsupportedLoraFormat;
                }

                switch (kind) {
                    .lora => {
                        const a_info = slot.a_info.?;
                        const b_info = slot.b_info.?;
                        const alpha = alpha_opt orelse @as(f32, @floatFromInt(slot.rank));
                        const scale: f32 = strength * (alpha / @as(f32, @floatFromInt(slot.rank)));

                        try raw_buf.resize(gpa, @intCast(a_info.byte_len));
                        try sf.readTensorInto(io, file, a_info, raw_buf.items);
                        try pack_buf.resize(gpa, @as(usize, slot.rank) * dims.k);
                        rotateAndPackABf16(raw_buf.items, a_info.dtype, slot.rank, dims.k, pack_buf.items);
                        try cuda.memory.copyHtoD(dev_buf + slot.off0, std.mem.sliceAsBytes(pack_buf.items));

                        try raw_buf.resize(gpa, @intCast(b_info.byte_len));
                        try sf.readTensorInto(io, file, b_info, raw_buf.items);
                        try pack_buf.resize(gpa, @as(usize, dims.m) * slot.rank_pad);
                        packBBf16Padded(raw_buf.items, b_info.dtype, dims.m, slot.rank, slot.rank_pad, pack_buf.items);
                        try cuda.memory.copyHtoD(dev_buf + slot.off1, std.mem.sliceAsBytes(pack_buf.items));

                        blocks[li][pi] = .{
                            .kind = .lora,
                            .off0 = slot.off0,
                            .off1 = slot.off1,
                            .rank = slot.rank,
                            .rank_pad = slot.rank_pad,
                            .scale = scale,
                        };
                    },
                    .lokr_full, .lokr_factor => {
                        // 1. Build `w1_f32 [p1, q1]` on CPU (direct or decomposed `w1_a @ w1_b * (alpha / r1)`).
                        try w1_f32_buf.resize(gpa, @as(usize, slot.p1) * slot.q1);
                        if (slot.lokr_w1) |w1_info| {
                            try raw_buf.resize(gpa, @intCast(w1_info.byte_len));
                            try sf.readTensorInto(io, file, w1_info, raw_buf.items);
                            lokr.buildW1DirectF32(raw_buf.items, w1_info.dtype, slot.p1, slot.q1, w1_f32_buf.items);
                        } else {
                            const w1a = slot.lokr_w1_a.?;
                            const w1b = slot.lokr_w1_b.?;
                            try raw_buf.resize(gpa, @intCast(w1a.byte_len));
                            try sf.readTensorInto(io, file, w1a, raw_buf.items);
                            try raw_buf2.resize(gpa, @intCast(w1b.byte_len));
                            try sf.readTensorInto(io, file, w1b, raw_buf2.items);
                            const w1_scale = lokr.lokrAlphaScale(alpha_opt, slot.r1);
                            lokr.buildW1FactorF32(raw_buf.items, w1a.dtype, raw_buf2.items, w1b.dtype, slot.p1, slot.r1, slot.q1, w1_scale, w1_f32_buf.items);
                        }
                        try cuda.memory.copyHtoD(dev_buf + slot.off0, std.mem.sliceAsBytes(w1_f32_buf.items));

                        // 2. Upload `w2 [p2, q2]` BF16 (direct) OR `w2_b [r2_pad, q2]` + `w2_a [p2, r2_pad]` BF16 (factorized).
                        var eff_scale: f32 = strength;
                        if (kind == .lokr_full) {
                            const w2_info = slot.lokr_w2.?;
                            try raw_buf.resize(gpa, @intCast(w2_info.byte_len));
                            try sf.readTensorInto(io, file, w2_info, raw_buf.items);
                            if (w2_info.dtype == .bf16) {
                                try cuda.memory.copyHtoD(dev_buf + slot.off1, raw_buf.items);
                            } else {
                                try pack_buf.resize(gpa, @as(usize, slot.p2) * slot.q2);
                                lokr.packMatrixBf16Padded(raw_buf.items, w2_info.dtype, slot.p2, slot.q2, slot.p2, slot.q2, pack_buf.items);
                                try cuda.memory.copyHtoD(dev_buf + slot.off1, std.mem.sliceAsBytes(pack_buf.items));
                            }
                        } else {
                            const w2a = slot.lokr_w2_a.?;
                            const w2b = slot.lokr_w2_b.?;
                            eff_scale = strength * lokr.lokrAlphaScale(alpha_opt, slot.r2);

                            try raw_buf.resize(gpa, @intCast(w2b.byte_len));
                            try sf.readTensorInto(io, file, w2b, raw_buf.items);
                            try pack_buf.resize(gpa, @as(usize, slot.r2_pad) * slot.q2);
                            lokr.packMatrixBf16Padded(raw_buf.items, w2b.dtype, slot.r2, slot.q2, slot.r2_pad, slot.q2, pack_buf.items);
                            try cuda.memory.copyHtoD(dev_buf + slot.off1, std.mem.sliceAsBytes(pack_buf.items));

                            try raw_buf.resize(gpa, @intCast(w2a.byte_len));
                            try sf.readTensorInto(io, file, w2a, raw_buf.items);
                            try pack_buf.resize(gpa, @as(usize, slot.p2) * slot.r2_pad);
                            lokr.packMatrixBf16Padded(raw_buf.items, w2a.dtype, slot.p2, slot.r2, slot.p2, slot.r2_pad, pack_buf.items);
                            try cuda.memory.copyHtoD(dev_buf + slot.off2, std.mem.sliceAsBytes(pack_buf.items));
                        }

                        blocks[li][pi] = .{
                            .kind = kind,
                            .off0 = slot.off0,
                            .off1 = slot.off1,
                            .off2 = slot.off2,
                            .p1 = slot.p1,
                            .q1 = slot.q1,
                            .p2 = slot.p2,
                            .q2 = slot.q2,
                            .r2_pad = slot.r2_pad,
                            .scale = eff_scale,
                        };
                    },
                }
            }
        }

        log.info("loaded ephemeral {s} DiT {s} ({d} projs, {d:.1} MiB VRAM, strength={d:.2})", .{
            target.familyName(),
            if (plan.has_lokr) "LoKr" else "LoRA",
            plan.matched_projs,
            @as(f64, @floatFromInt(alloc_bytes)) / (1024.0 * 1024.0),
            strength,
        });

        return .{
            .target = target,
            .dev_buf = dev_buf,
            .total_bytes = alloc_bytes,
            .max_rank_pad = plan.max_rank_pad,
            .max_lokr_t_elems = plan.max_lokr_t_elems,
            .max_lokr_single_t_elems = plan.max_lokr_single_t_elems,
            .max_lokr_h_elems = plan.max_lokr_h_elems,
            .max_lokr_single_h_elems = plan.max_lokr_single_h_elems,
            .has_lokr = plan.has_lokr,
            .matched_projs = plan.matched_projs,
            .blocks = blocks,
        };
    }

    /// Returns `true` when this adapter has an active LoKr entry on `(layer_idx, proj_idx)`.
    pub fn hasLokrOn(self: *const DeviceLora, layer_idx: usize, proj_idx: u3) bool {
        if (!self.has_lokr) return false;
        const p = self.blocks[layer_idx][proj_idx] orelse return false;
        return p.kind != .lora and p.scale != 0.0;
    }

    /// Launches this adapter's delta on `(layer_idx, proj_idx)` (`lora`, `lokr_full`, or `lokr_factor`, `#186`).
    pub fn applyProj(
        self: *const DeviceLora,
        fns: *const root.KernelFns,
        layer_idx: usize,
        proj_idx: u3,
        xq: DevicePtr,
        xs: DevicePtr,
        x_f32: DevicePtr,
        h_scratch: DevicePtr,
        t_scratch: DevicePtr,
        g_p: DevicePtr,
        g_t: DevicePtr,
        out: DevicePtr,
        n_rows: u32,
        m_cols: u32,
        k_dim: u32,
        prefix_len: u32,
        epilogue: u32,
        stream: ?cuda.Stream,
    ) cuda.Error!void {
        const p = self.blocks[layer_idx][proj_idx] orelse return;
        if (p.scale == 0.0) return;
        switch (p.kind) {
            .lora => try fns.launchDitLoraDelta(
                xq,
                xs,
                self.dev_buf + p.off0,
                self.dev_buf + p.off1,
                h_scratch,
                g_p,
                g_t,
                out,
                n_rows,
                m_cols,
                k_dim,
                p.rank,
                p.rank_pad,
                prefix_len,
                epilogue,
                p.scale,
                stream,
            ),
            .lokr_full, .lokr_factor => try fns.launchDitLokrDelta(
                x_f32,
                self.dev_buf + p.off0,
                self.dev_buf + p.off1,
                if (p.kind == .lokr_factor) self.dev_buf + p.off2 else 0,
                h_scratch,
                t_scratch,
                g_p,
                g_t,
                out,
                n_rows,
                p.p1,
                p.q1,
                p.p2,
                p.q2,
                p.r2_pad,
                prefix_len,
                epilogue,
                p.scale,
                stream,
            ),
        }
    }

    /// Frees 100% of ephemeral adapter VRAM.
    pub fn deinit(self: *DeviceLora) void {
        cuda.memory.free(self.dev_buf) catch |err| log.warn("dit lora dev_buf free failed: {t}", .{err});
        self.* = undefined;
    }
};

/// Summarizes combined scratch sizing across a slice of loaded `DeviceLora` adapters (`#186`).
pub fn estimateLoadedScratch(loras: []const DeviceLora) VramEstimate {
    var est: VramEstimate = .{};
    for (loras) |l| {
        est.weight_bytes += l.total_bytes;
        est.max_rank_pad = @max(est.max_rank_pad, l.max_rank_pad);
        est.max_lokr_t_elems = @max(est.max_lokr_t_elems, l.max_lokr_t_elems);
        est.max_lokr_single_t_elems = @max(est.max_lokr_single_t_elems, l.max_lokr_single_t_elems);
        est.max_lokr_h_elems = @max(est.max_lokr_h_elems, l.max_lokr_h_elems);
        est.max_lokr_single_h_elems = @max(est.max_lokr_single_h_elems, l.max_lokr_single_h_elems);
        est.has_lokr = est.has_lokr or l.has_lokr;
    }
    return est;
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
                block[i] = lokr.readElemF32(raw_a, dtype, g_base + i);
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
    lokr.packMatrixBf16Padded(raw_b, dtype, m_cols, rank, m_cols, rank_pad, dst_u16);
}

// ============================================================================
// Unit Tests (CPU reference math + Safetensors LoRA & LoKr header parsing)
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

    try std.testing.expect(parseTensorKey("diffusion_model.transformer_blocks.32.attn.to_q.lora_A.weight", num_layers) == null);
    try std.testing.expect(parseTensorKey("txt_in.in_layer.lora_A.weight", num_layers) == null);
}

test "ConvRot H_256 LoRA identity: (x @ H_256) @ (A @ H_256)^T == x @ A^T and gated epilogue" {
    const gpa = std.testing.allocator;
    const n_rows: usize = 4;
    const k_dim: u32 = 512;
    const rank: u32 = 8;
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
    try std.testing.expect(dot_num / (@sqrt(norm_ref) * @sqrt(norm_got)) > 0.999);
}

test "ParsedPlan parses synthetic LoRA and LoKr headers for Qwen-Image-2.1 and Ideogram 4.6 (#186)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // 1. Qwen-Image-2.1 mixed LoRA + factorized LoKr header.
    const a0_b: u64 = 16 * inner_dim * 2;
    const b0_b: u64 = inner_dim * 16 * 2;
    const w1_b: u64 = 4 * 4 * 2;
    const w2a_b: u64 = (2 * mlp_hidden / 4) * 8 * 2;
    const w2b_b: u64 = 8 * (inner_dim / 4) * 2;
    const o1 = a0_b;
    const o2 = o1 + b0_b;
    const o3 = o2 + w1_b;
    const o4 = o3 + w2a_b;
    const o5 = o4 + w2b_b;

    const hdr_q = try gpa.print(
        "{{" ++
            "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight\":{{\"dtype\":\"BF16\",\"shape\":[16,4096],\"data_offsets\":[0,{d}]}}," ++
            "\"diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight\":{{\"dtype\":\"BF16\",\"shape\":[4096,16],\"data_offsets\":[{d},{d}]}}," ++
            "\"diffusion_model.transformer_blocks.5.img_mlp.gate_up.lokr_w1\":{{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[{d},{d}]}}," ++
            "\"diffusion_model.transformer_blocks.5.img_mlp.gate_up.lokr_w2_a\":{{\"dtype\":\"BF16\",\"shape\":[6144,8],\"data_offsets\":[{d},{d}]}}," ++
            "\"diffusion_model.transformer_blocks.5.img_mlp.gate_up.lokr_w2_b\":{{\"dtype\":\"BF16\",\"shape\":[8,1024],\"data_offsets\":[{d},{d}]}}" ++
            "}}",
        .{ o1, o1, o2, o2, o3, o3, o4, o4, o5 },
    );
    defer gpa.free(hdr_q);

    {
        const f = try tmp.dir.createFile(io, "qwen_lokr.safetensors", .{ .truncate = true });
        defer f.close(io);
        var len_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_le, hdr_q.len, .little);
        try f.writePositionalAll(io, &len_le, 0);
        try f.writePositionalAll(io, hdr_q, 8);
        try f.writePositionalAll(io, &[_]u8{0}, 8 + hdr_q.len + o5 - 1);
    }
    const p_q = try tmp.dir.realPathFileAlloc(io, "qwen_lokr.safetensors", gpa);
    defer gpa.free(p_q);
    var sf_q = try SafetensorsFile.open(gpa, io, p_q);
    defer sf_q.deinit();

    const sum_q = inspectSafetensorsHeader(&sf_q);
    try std.testing.expect(sum_q.compatible_qwen21);
    try std.testing.expect(!sum_q.compatible_ideogram46);
    try std.testing.expect(sum_q.is_lokr);
    const plan_q = try ParsedPlan.parseFromSafetensorsFor(&sf_q, .qwen21);
    try std.testing.expectEqual(@as(u32, 2), plan_q.matched_projs);
    try std.testing.expectEqual(@as(u32, 4 * 6144), plan_q.max_lokr_t_elems);
    try std.testing.expectEqual(@as(u32, 4 * 16), plan_q.max_lokr_h_elems);

    // 2. Ideogram 4.6 full-matrix LoKr header (`layers.0.attention.qkv` + `layers.0.adaln_modulation`).
    const qkv_w2_b: u64 = 3456 * 1152 * 2;
    const ada_w2_b: u64 = 4608 * 128 * 2;
    const io1 = w1_b;
    const io2 = io1 + qkv_w2_b;
    const io3 = io2 + w1_b;
    const io4 = io3 + ada_w2_b;
    const hdr_i = try gpa.print(
        "{{" ++
            "\"diffusion_model.layers.0.attention.qkv.lokr_w1\":{{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,{d}]}}," ++
            "\"diffusion_model.layers.0.attention.qkv.lokr_w2\":{{\"dtype\":\"BF16\",\"shape\":[3456,1152],\"data_offsets\":[{d},{d}]}}," ++
            "\"diffusion_model.layers.0.adaln_modulation.lokr_w1\":{{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[{d},{d}]}}," ++
            "\"diffusion_model.layers.0.adaln_modulation.lokr_w2\":{{\"dtype\":\"BF16\",\"shape\":[4608,128],\"data_offsets\":[{d},{d}]}}" ++
            "}}",
        .{ io1, io1, io2, io2, io3, io3, io4 },
    );
    defer gpa.free(hdr_i);

    {
        const f = try tmp.dir.createFile(io, "ideo_lokr.safetensors", .{ .truncate = true });
        defer f.close(io);
        var len_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_le, hdr_i.len, .little);
        try f.writePositionalAll(io, &len_le, 0);
        try f.writePositionalAll(io, hdr_i, 8);
        try f.writePositionalAll(io, &[_]u8{0}, 8 + hdr_i.len + io4 - 1);
    }
    const p_i = try tmp.dir.realPathFileAlloc(io, "ideo_lokr.safetensors", gpa);
    defer gpa.free(p_i);
    var sf_i = try SafetensorsFile.open(gpa, io, p_i);
    defer sf_i.deinit();

    const sum_i = inspectSafetensorsHeader(&sf_i);
    try std.testing.expect(!sum_i.compatible_qwen21);
    try std.testing.expect(sum_i.compatible_ideogram46);
    try std.testing.expect(sum_i.is_lokr);
    const plan_i = try ParsedPlan.parseFromSafetensorsFor(&sf_i, .ideogram46);
    try std.testing.expectEqual(@as(u32, 2), plan_i.matched_projs);
    // Multi-row T scratch sized by qkv (4 * 3456), while single-row adaln_mod (4 * 4608) stays separate!
    try std.testing.expectEqual(@as(u32, 4 * 3456), plan_i.max_lokr_t_elems);
    try std.testing.expectEqual(@as(u32, 4 * 4608), plan_i.max_lokr_single_t_elems);
}

test "ParsedPlan parses real Realism_Engine_Ideogram_4_6_V1.safetensors when present on disk (#186)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const path = "/home/vsidot/probe/ComfyUI/models/loras/ideogram46/Realism_Engine_Ideogram_4_6_V1.safetensors";
    var sf = SafetensorsFile.open(gpa, io, path) catch |err| switch (err) {
        error.OpenFailed => return,
        else => return err,
    };
    defer sf.deinit();

    const sum = inspectSafetensorsHeader(&sf);
    try std.testing.expect(!sum.compatible_qwen21);
    try std.testing.expect(sum.compatible_ideogram46);
    try std.testing.expect(sum.is_lokr);
    const plan = try ParsedPlan.parseFromSafetensorsFor(&sf, .ideogram46);
    try std.testing.expectEqual(@as(u32, 34 * 6), plan.matched_projs);
    try std.testing.expect(plan.total_vram_bytes > 1050 * 1024 * 1024);
    try std.testing.expect(plan.total_vram_bytes < 1200 * 1024 * 1024);
}
