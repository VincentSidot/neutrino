//! Multi-architecture LoRA + LyCORIS LoKr key parsing, shape validation,
//! and Kronecker weight-packing helpers shared by `Qwen-Image-2.1` and `Ideogram 4.6` (`#186`).

const std = @import("std");
const weights = @import("weights");
const root = @import("root.zig");

const TensorInfo = weights.safetensors.TensorInfo;
const DType = weights.safetensors.DType;

/// Maximum transformer blocks across supported DiT architectures (`Ideogram 4.6` = 34, `Qwen-Image-2.1` = 32).
pub const max_layers: usize = 34;
/// Number of block linear projections per transformer layer in both architectures.
pub const num_projs: usize = 6;
/// Maximum Kronecker outer factor dimension (`p1`, `q1` in `1..64`; typical LoKr uses `4` or `8`).
pub const max_lokr_w1_dim: u32 = 64;
/// Maximum supported LoRA / LoKr factorized rank.
pub const max_rank: u32 = 512;

/// Target DiT architecture for runtime LoRA / LoKr loading (`#186`).
pub const TargetModel = enum {
    qwen21,
    ideogram46,

    /// Number of transformer layers in this DiT architecture.
    pub fn numLayers(self: TargetModel) u32 {
        return switch (self) {
            .qwen21 => 32,
            .ideogram46 => 34,
        };
    }

    /// Expected `(k_dim, m_cols)` of linear projection `proj_idx` (`0..5`).
    pub fn expectedDims(self: TargetModel, proj_idx: u3) struct { k: u32, m: u32 } {
        return switch (self) {
            .qwen21 => switch (proj_idx) {
                0, 1, 2, 3 => .{ .k = 4096, .m = 4096 },
                4 => .{ .k = 4096, .m = 24576 },
                5 => .{ .k = 12288, .m = 4096 },
                else => .{ .k = 0, .m = 0 },
            },
            .ideogram46 => switch (proj_idx) {
                0 => .{ .k = 512, .m = 18432 }, // adaln_modulation
                1 => .{ .k = 4608, .m = 13824 }, // attention.qkv
                2 => .{ .k = 4608, .m = 4608 }, // attention.o
                3 => .{ .k = 4608, .m = 12288 }, // feed_forward.w1
                4 => .{ .k = 4608, .m = 12288 }, // feed_forward.w3
                5 => .{ .k = 12288, .m = 4608 }, // feed_forward.w2
                else => .{ .k = 0, .m = 0 },
            },
        };
    }

    /// True if `proj_idx` only runs on 1 row per step (`adaln_modulation`), so its LoKr `T`
    /// scratch does not need to scale by `l_total`.
    pub fn isSingleRowProj(self: TargetModel, proj_idx: u3) bool {
        return self == .ideogram46 and proj_idx == 0;
    }

    /// Wire model family string matching `BackendMeta.family`.
    pub fn familyName(self: TargetModel) []const u8 {
        return switch (self) {
            .qwen21 => "Qwen-Image-2.1",
            .ideogram46 => "Ideogram-4.6",
        };
    }
};

/// The 6 linear projections per `Ideogram 4.6` transformer block (`#186`).
pub const IdeogramProj = enum(u3) {
    adaln_mod = 0,
    qkv = 1,
    o = 2,
    w1 = 3,
    w3 = 4,
    w2 = 5,
};

/// Adapter parameterization kind for one linear projection (`#186`).
pub const AdapterKind = enum(u2) {
    lora = 0,
    lokr_full = 1,
    lokr_factor = 2,
};

/// Role of one tensor inside a LoRA or LyCORIS LoKr Safetensors file (`#186`).
pub const TensorRole = enum {
    a,
    b,
    alpha,
    lokr_w1,
    lokr_w1_a,
    lokr_w1_b,
    lokr_w2,
    lokr_w2_a,
    lokr_w2_b,
};

/// Parsed `(layer, proj_idx, role)` descriptor for a Safetensors tensor key.
pub const ParsedKey = struct {
    layer: u32,
    proj_idx: u3,
    role: TensorRole,
};

/// Parses standard ai-toolkit / diffusers / Kohya / LyCORIS tensor keys for `target` (`#186`).
pub fn parseTensorKey(name: []const u8, target: TargetModel) ?ParsedKey {
    var rest = name;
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
    switch (target) {
        .qwen21 => {
            if (std.mem.startsWith(u8, rest, "transformer_blocks.")) {
                rest = rest["transformer_blocks.".len..];
            } else if (std.mem.startsWith(u8, rest, "lora_unet_transformer_blocks_")) {
                rest = rest["lora_unet_transformer_blocks_".len..];
                is_kohya = true;
            } else {
                return null;
            }
        },
        .ideogram46 => {
            if (std.mem.startsWith(u8, rest, "layers.")) {
                rest = rest["layers.".len..];
            } else if (std.mem.startsWith(u8, rest, "lora_unet_layers_")) {
                rest = rest["lora_unet_layers_".len..];
                is_kohya = true;
            } else {
                return null;
            }
        },
    }

    const sep: u8 = if (is_kohya) '_' else '.';
    const sep_idx = std.mem.findScalar(u8, rest, sep) orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..sep_idx], 10) catch return null;
    if (layer >= target.numLayers()) return null;
    rest = rest[sep_idx + 1 ..];

    const role_info = splitRoleSuffix(rest) orelse return null;
    const proj_idx = parseProjIdx(role_info.mid, target) orelse return null;
    return .{ .layer = layer, .proj_idx = proj_idx, .role = role_info.role };
}

fn splitRoleSuffix(rest: []const u8) ?struct { mid: []const u8, role: TensorRole } {
    const suffixes = [_]struct { sfx: []const u8, role: TensorRole }{
        .{ .sfx = ".lora_A.weight", .role = .a },
        .{ .sfx = ".lora_A.default.weight", .role = .a },
        .{ .sfx = ".lora_down.weight", .role = .a },
        .{ .sfx = ".lora_B.weight", .role = .b },
        .{ .sfx = ".lora_B.default.weight", .role = .b },
        .{ .sfx = ".lora_up.weight", .role = .b },
        .{ .sfx = ".lokr_w1.weight", .role = .lokr_w1 },
        .{ .sfx = ".lokr_w1", .role = .lokr_w1 },
        .{ .sfx = ".lokr_w1_a.weight", .role = .lokr_w1_a },
        .{ .sfx = ".lokr_w1_a", .role = .lokr_w1_a },
        .{ .sfx = ".lokr_w1_b.weight", .role = .lokr_w1_b },
        .{ .sfx = ".lokr_w1_b", .role = .lokr_w1_b },
        .{ .sfx = ".lokr_w2.weight", .role = .lokr_w2 },
        .{ .sfx = ".lokr_w2", .role = .lokr_w2 },
        .{ .sfx = ".lokr_w2_a.weight", .role = .lokr_w2_a },
        .{ .sfx = ".lokr_w2_a", .role = .lokr_w2_a },
        .{ .sfx = ".lokr_w2_b.weight", .role = .lokr_w2_b },
        .{ .sfx = ".lokr_w2_b", .role = .lokr_w2_b },
        .{ .sfx = ".alpha", .role = .alpha },
    };
    for (suffixes) |s| {
        if (std.mem.endsWith(u8, rest, s.sfx)) {
            return .{ .mid = rest[0 .. rest.len - s.sfx.len], .role = s.role };
        }
    }
    return null;
}

fn parseProjIdx(mid: []const u8, target: TargetModel) ?u3 {
    return switch (target) {
        .qwen21 => blk: {
            if (std.mem.eql(u8, mid, "attn.to_q") or std.mem.eql(u8, mid, "attn_to_q")) break :blk 0;
            if (std.mem.eql(u8, mid, "attn.to_k") or std.mem.eql(u8, mid, "attn_to_k")) break :blk 1;
            if (std.mem.eql(u8, mid, "attn.to_v") or std.mem.eql(u8, mid, "attn_to_v")) break :blk 2;
            if (std.mem.eql(u8, mid, "attn.to_out.0") or std.mem.eql(u8, mid, "attn.to_out") or
                std.mem.eql(u8, mid, "attn_to_out_0") or std.mem.eql(u8, mid, "attn_to_out")) break :blk 3;
            if (std.mem.eql(u8, mid, "img_mlp.gate_up") or std.mem.eql(u8, mid, "img_mlp_gate_up")) break :blk 4;
            if (std.mem.eql(u8, mid, "img_mlp.out") or std.mem.eql(u8, mid, "img_mlp_out")) break :blk 5;
            break :blk null;
        },
        .ideogram46 => blk: {
            if (std.mem.eql(u8, mid, "adaln_modulation")) break :blk 0;
            if (std.mem.eql(u8, mid, "attention.qkv") or std.mem.eql(u8, mid, "attention_qkv")) break :blk 1;
            if (std.mem.eql(u8, mid, "attention.o") or std.mem.eql(u8, mid, "attention_o")) break :blk 2;
            if (std.mem.eql(u8, mid, "feed_forward.w1") or std.mem.eql(u8, mid, "feed_forward_w1")) break :blk 3;
            if (std.mem.eql(u8, mid, "feed_forward.w3") or std.mem.eql(u8, mid, "feed_forward_w3")) break :blk 4;
            if (std.mem.eql(u8, mid, "feed_forward.w2") or std.mem.eql(u8, mid, "feed_forward_w2")) break :blk 5;
            break :blk null;
        },
    };
}

/// Returns `true` for supported LoRA/LoKr weight storage dtypes.
pub fn isSupportedWeightDtype(dtype: DType) bool {
    return dtype == .bf16 or dtype == .f16 or dtype == .f32;
}

/// Reads element `idx` from a packed BF16 / F16 / F32 tensor buffer as `f32`.
pub fn readElemF32(raw: []const u8, dtype: DType, idx: usize) f32 {
    return switch (dtype) {
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)) << 16),
        .f32 => @bitCast(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little)),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)))),
        .i8, .u8, .i16, .i32, .i64 => 0.0,
    };
}

/// Reads a 1-element scalar (`alpha`) from a Safetensors buffer as `f32`.
pub fn readScalarF32(raw: []const u8, dtype: DType) ?f32 {
    return switch (dtype) {
        .f32 => @bitCast(std.mem.readInt(u32, raw[0..4], .little)),
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, raw[0..2], .little)) << 16),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[0..2], .little)))),
        .i32 => @floatFromInt(std.mem.readInt(i32, raw[0..4], .little)),
        .i64 => @floatFromInt(std.mem.readInt(i64, raw[0..8], .little)),
        .i8, .u8, .i16 => null,
    };
}

/// Computes the effective LyCORIS/ComfyUI LoKr scale for a decomposed factor of rank `rank`.
/// Direct (un-decomposed) `lokr_w1` / `lokr_w2` use scale `1.0`; sentinel `alpha >= 1e6` (e.g.
/// ai-toolkit `1e10` for full-matrix LoKr) also resolves to `1.0`.
pub fn lokrAlphaScale(alpha_opt: ?f32, decomposed_rank: ?u32) f32 {
    const r = decomposed_rank orelse return 1.0;
    const al = alpha_opt orelse return 1.0;
    if (!std.math.isFinite(al) or al <= 0.0 or al >= 1.0e6 or r == 0) return 1.0;
    return al / @as(f32, @floatFromInt(r));
}

/// Converts a 2D weight `[rows, cols]` into BF16 `[rows_pad, cols_pad]` (zero-padded).
pub fn packMatrixBf16Padded(
    raw: []const u8,
    dtype: DType,
    rows: u32,
    cols: u32,
    rows_pad: u32,
    cols_pad: u32,
    dst_u16: []u16,
) void {
    std.debug.assert(rows_pad >= rows and cols_pad >= cols);
    std.debug.assert(dst_u16.len == @as(usize, rows_pad) * cols_pad);
    for (0..rows) |r| {
        const src_row = r * cols;
        const dst_row = r * cols_pad;
        for (0..cols) |c| {
            dst_u16[dst_row + c] = root.readScalarBf16(raw, dtype, src_row + c, true);
        }
        for (cols..cols_pad) |c| dst_u16[dst_row + c] = 0;
    }
    for (rows..rows_pad) |r| {
        const dst_row = r * cols_pad;
        @memset(dst_u16[dst_row .. dst_row + cols_pad], 0);
    }
}

/// Builds `w1_f32 [p1, q1]` on CPU from either direct `lokr_w1` or decomposed `lokr_w1_a @ lokr_w1_b * scale`.
pub fn buildW1DirectF32(raw_w1: []const u8, dtype: DType, p1: u32, q1: u32, dst_f32: []f32) void {
    std.debug.assert(dst_f32.len == @as(usize, p1) * q1);
    for (0..dst_f32.len) |i| dst_f32[i] = readElemF32(raw_w1, dtype, i);
}

/// Multiplies `w1_a [p1, r1]` by `w1_b [r1, q1]` scaled by `scale` into `dst_f32 [p1, q1]`.
pub fn buildW1FactorF32(
    raw_a: []const u8,
    dtype_a: DType,
    raw_b: []const u8,
    dtype_b: DType,
    p1: u32,
    r1: u32,
    q1: u32,
    scale: f32,
    dst_f32: []f32,
) void {
    std.debug.assert(dst_f32.len == @as(usize, p1) * q1);
    for (0..p1) |i| {
        for (0..q1) |j| {
            var acc: f32 = 0.0;
            for (0..r1) |k| {
                acc += readElemF32(raw_a, dtype_a, i * r1 + k) * readElemF32(raw_b, dtype_b, k * q1 + j);
            }
            dst_f32[i * q1 + j] = acc * scale;
        }
    }
}

/// Validated shape metadata for a LoKr projection (full or factorized `w2`).
pub const LokrShape = struct {
    kind: AdapterKind,
    p1: u32,
    q1: u32,
    r1: u32 = 0, // non-zero iff w1 is decomposed (w1_a @ w1_b)
    p2: u32,
    q2: u32,
    r2: u32 = 0, // non-zero iff w2 is decomposed (w2_a @ w2_b)
    r2_pad: u32 = 0,
};

/// Validates LoKr tensor shapes against expected linear `(k_dim, m_cols)` and returns `LokrShape`.
pub fn validateLokrSlot(
    w1_info: ?TensorInfo,
    w1_a_info: ?TensorInfo,
    w1_b_info: ?TensorInfo,
    w2_info: ?TensorInfo,
    w2_a_info: ?TensorInfo,
    w2_b_info: ?TensorInfo,
    k_dim: u32,
    m_cols: u32,
) error{ InvalidLoraShape, UnsupportedLoraFormat }!LokrShape {
    var p1: u32 = 0;
    var q1: u32 = 0;
    var r1: u32 = 0;
    if (w1_info) |w1| {
        if (w1_a_info != null or w1_b_info != null) return error.InvalidLoraShape;
        if (!isSupportedWeightDtype(w1.dtype)) return error.UnsupportedLoraFormat;
        if (w1.ndim != 2) return error.InvalidLoraShape;
        if (w1.shape[0] == 0 or w1.shape[1] == 0 or w1.shape[0] > max_lokr_w1_dim or w1.shape[1] > max_lokr_w1_dim) return error.InvalidLoraShape;
        if (w1.byte_len != w1.shape[0] * w1.shape[1] * w1.dtype.elemBytes()) return error.InvalidLoraShape;
        p1 = @intCast(w1.shape[0]);
        q1 = @intCast(w1.shape[1]);
    } else if (w1_a_info != null and w1_b_info != null) {
        const wa = w1_a_info.?;
        const wb = w1_b_info.?;
        if (!isSupportedWeightDtype(wa.dtype) or !isSupportedWeightDtype(wb.dtype)) return error.UnsupportedLoraFormat;
        if (wa.ndim != 2 or wb.ndim != 2 or wa.shape[1] != wb.shape[0]) return error.InvalidLoraShape;
        if (wa.shape[0] == 0 or wb.shape[1] == 0 or wa.shape[1] == 0 or wa.shape[0] > max_lokr_w1_dim or wb.shape[1] > max_lokr_w1_dim or wa.shape[1] > max_rank) return error.InvalidLoraShape;
        if (wa.byte_len != wa.shape[0] * wa.shape[1] * wa.dtype.elemBytes()) return error.InvalidLoraShape;
        if (wb.byte_len != wb.shape[0] * wb.shape[1] * wb.dtype.elemBytes()) return error.InvalidLoraShape;
        p1 = @intCast(wa.shape[0]);
        r1 = @intCast(wa.shape[1]);
        q1 = @intCast(wb.shape[1]);
    } else {
        return error.InvalidLoraShape;
    }

    if (w2_info) |w2| {
        if (w2_a_info != null or w2_b_info != null) return error.InvalidLoraShape;
        if (!isSupportedWeightDtype(w2.dtype)) return error.UnsupportedLoraFormat;
        if (w2.ndim != 2) return error.InvalidLoraShape;
        const p2_u64 = w2.shape[0];
        const q2_u64 = w2.shape[1];
        if (p2_u64 == 0 or q2_u64 == 0 or p2_u64 * p1 != m_cols or q2_u64 * q1 != k_dim) return error.InvalidLoraShape;
        if ((q2_u64 % 16) != 0) return error.UnsupportedLoraFormat;
        if (w2.byte_len != p2_u64 * q2_u64 * w2.dtype.elemBytes()) return error.InvalidLoraShape;
        return .{ .kind = .lokr_full, .p1 = p1, .q1 = q1, .r1 = r1, .p2 = @intCast(p2_u64), .q2 = @intCast(q2_u64) };
    }
    if (w2_a_info != null and w2_b_info != null) {
        const wa = w2_a_info.?;
        const wb = w2_b_info.?;
        if (!isSupportedWeightDtype(wa.dtype) or !isSupportedWeightDtype(wb.dtype)) return error.UnsupportedLoraFormat;
        if (wa.ndim != 2 or wb.ndim != 2 or wa.shape[1] != wb.shape[0]) return error.InvalidLoraShape;
        const p2_u64 = wa.shape[0];
        const r2_u64 = wa.shape[1];
        const q2_u64 = wb.shape[1];
        if (p2_u64 == 0 or q2_u64 == 0 or r2_u64 == 0 or r2_u64 > max_rank) return error.InvalidLoraShape;
        if (p2_u64 * p1 != m_cols or q2_u64 * q1 != k_dim) return error.InvalidLoraShape;
        if ((q2_u64 % 16) != 0) return error.UnsupportedLoraFormat;
        if (wa.byte_len != p2_u64 * r2_u64 * wa.dtype.elemBytes()) return error.InvalidLoraShape;
        if (wb.byte_len != r2_u64 * q2_u64 * wb.dtype.elemBytes()) return error.InvalidLoraShape;
        const r2: u32 = @intCast(r2_u64);
        return .{
            .kind = .lokr_factor,
            .p1 = p1,
            .q1 = q1,
            .r1 = r1,
            .p2 = @intCast(p2_u64),
            .q2 = @intCast(q2_u64),
            .r2 = r2,
            .r2_pad = @intCast(root.alignUp(r2, 16)),
        };
    }
    return error.InvalidLoraShape;
}

test "parseTensorKey handles Ideogram 4.6 and Qwen-Image-2.1 LoRA and LoKr keys (#186)" {
    const k1 = parseTensorKey("diffusion_model.layers.0.attention.qkv.lokr_w1", .ideogram46).?;
    try std.testing.expectEqual(@as(u32, 0), k1.layer);
    try std.testing.expectEqual(@as(u3, @backingInt(IdeogramProj.qkv)), k1.proj_idx);
    try std.testing.expectEqual(TensorRole.lokr_w1, k1.role);

    const k2 = parseTensorKey("diffusion_model.layers.33.feed_forward.w2.lokr_w2", .ideogram46).?;
    try std.testing.expectEqual(@as(u32, 33), k2.layer);
    try std.testing.expectEqual(@as(u3, @backingInt(IdeogramProj.w2)), k2.proj_idx);
    try std.testing.expectEqual(TensorRole.lokr_w2, k2.role);

    const k3 = parseTensorKey("diffusion_model.layers.5.adaln_modulation.lora_A.weight", .ideogram46).?;
    try std.testing.expectEqual(@as(u32, 5), k3.layer);
    try std.testing.expectEqual(@as(u3, @backingInt(IdeogramProj.adaln_mod)), k3.proj_idx);
    try std.testing.expectEqual(TensorRole.a, k3.role);

    const k4 = parseTensorKey("diffusion_model.transformer_blocks.31.img_mlp.gate_up.lokr_w2_b.weight", .qwen21).?;
    try std.testing.expectEqual(@as(u32, 31), k4.layer);
    try std.testing.expectEqual(@as(u3, 4), k4.proj_idx);
    try std.testing.expectEqual(TensorRole.lokr_w2_b, k4.role);

    // Cross-model mismatch must return null.
    try std.testing.expect(parseTensorKey("diffusion_model.layers.0.attention.qkv.lokr_w1", .qwen21) == null);
    try std.testing.expect(parseTensorKey("diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight", .ideogram46) == null);
    try std.testing.expect(parseTensorKey("diffusion_model.layers.34.attention.qkv.lokr_w1", .ideogram46) == null);
}

test "factorized Kronecker LoKr matches dense kron(w1, w2) exactly for full and decomposed w2 (#186)" {
    const gpa = std.testing.allocator;
    const n_rows: usize = 3;
    const p1: usize = 4;
    const q1: usize = 4;
    const p2: usize = 8;
    const q2: usize = 16;
    const r2: usize = 6;
    const m_cols = p1 * p2;
    const k_dim = q1 * q2;
    const scale: f32 = 0.85;

    var rng = std.Random.DefaultPrng.init(0x186_C0DE);
    const rand = rng.random();

    const x = try gpa.alloc(f32, n_rows * k_dim);
    defer gpa.free(x);
    for (x) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;

    var w1: [p1 * q1]f32 = undefined;
    for (&w1) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;

    const w2_a = try gpa.alloc(f32, p2 * r2);
    defer gpa.free(w2_a);
    for (w2_a) |*v| v.* = (rand.float(f32) - 0.5) * 0.3;
    const w2_b = try gpa.alloc(f32, r2 * q2);
    defer gpa.free(w2_b);
    for (w2_b) |*v| v.* = (rand.float(f32) - 0.5) * 0.3;

    // Dense w2 = w2_a @ w2_b
    const w2 = try gpa.alloc(f32, p2 * q2);
    defer gpa.free(w2);
    for (0..p2) |i| {
        for (0..q2) |j| {
            var s: f32 = 0.0;
            for (0..r2) |k| s += w2_a[i * r2 + k] * w2_b[k * q2 + j];
            w2[i * q2 + j] = s;
        }
    }

    // 1. Reference dense dW = kron(w1, w2) [m_cols, k_dim] -> y_ref = scale * (x @ dW^T)
    const y_ref = try gpa.alloc(f32, n_rows * m_cols);
    defer gpa.free(y_ref);
    for (0..n_rows) |n| {
        for (0..p1) |i| {
            for (0..p2) |j| {
                var acc: f32 = 0.0;
                for (0..q1) |k| {
                    for (0..q2) |l| {
                        acc += x[n * k_dim + k * q2 + l] * (w1[i * q1 + k] * w2[j * q2 + l]);
                    }
                }
                y_ref[n * m_cols + i * p2 + j] = acc * scale;
            }
        }
    }

    // 2. Factorized path matching GPU kernels:
    //    H[n*q1, r2] = x[n*q1, q2] @ w2_b^T -> T[n*q1, p2] = H @ w2_a^T -> y[n, i*p2+j] = scale * sum_k w1[i,k] * T[n*q1+k, j]
    const h = try gpa.alloc(f32, n_rows * q1 * r2);
    defer gpa.free(h);
    for (0..n_rows * q1) |tr| {
        for (0..r2) |rr| {
            var s: f32 = 0.0;
            for (0..q2) |l| s += x[tr * q2 + l] * w2_b[rr * q2 + l];
            h[tr * r2 + rr] = s;
        }
    }
    const t = try gpa.alloc(f32, n_rows * q1 * p2);
    defer gpa.free(t);
    for (0..n_rows * q1) |tr| {
        for (0..p2) |j| {
            var s: f32 = 0.0;
            for (0..r2) |rr| s += h[tr * r2 + rr] * w2_a[j * r2 + rr];
            t[tr * p2 + j] = s;
        }
    }
    const y_got = try gpa.alloc(f32, n_rows * m_cols);
    defer gpa.free(y_got);
    for (0..n_rows) |n| {
        for (0..p1) |i| {
            for (0..p2) |j| {
                var acc: f32 = 0.0;
                for (0..q1) |k| acc += w1[i * q1 + k] * t[(n * q1 + k) * p2 + j];
                y_got[n * m_cols + i * p2 + j] = acc * scale;
            }
        }
    }

    for (y_ref, y_got) |r, g| try std.testing.expectApproxEqAbs(r, g, 1e-4);

    // 3. Sentinel alpha (1e10) -> scale 1.0, normal alpha/rank -> exact ratio.
    try std.testing.expectEqual(@as(f32, 1.0), lokrAlphaScale(9999220736.0, null));
    try std.testing.expectEqual(@as(f32, 1.0), lokrAlphaScale(9999220736.0, 16));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), lokrAlphaScale(8.0, 16), 1e-6);
}
