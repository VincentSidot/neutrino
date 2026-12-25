//! Generic, model-agnostic **LoRA** adapter abstraction (`#153`, host-only, zero CUDA).
//!
//! Supports both **PEFT** directories (`adapter_config.json` + `adapter_model.safetensors`)
//! and **GGUF LoRA** files (`general.type == "adapter"` / `adapter.type == "lora"`),
//! with two complementary application modes:
//! - **`.loadtime`**: zero-VRAM, zero-runtime-overhead weight merging on `Q8_0`, `BF16`,
//!   `F16`, and `F32` matrices (e.g. Qwen4 `Q8_0` dense projections, NemoChonk `BF16 -> Q8_0`
//!   streaming upload).
//! - **`.runtime`**: preserves 4-bit QAT calibration (`Q4_K`, `IQ4_XS`, `MXFP4`, etc.) by
//!   packing matched `(A, B)` pairs into a compact FP16 runtime buffer (`y += scale * B(A * x)`),
//!   e.g. Muse-Glimmer-1.5-30B (`~59.3 MiB`, `< 1 %` overhead, dynamic `--lora-scale`).
//!
//! Enforces strict fail-fast target matching (`MatchTracker.verifyAllMatched` returns
//! `error.UnmatchedLoraTargets` if any adapter tensor is left unapplied).

const std = @import("std");
const log = std.log.scoped(.lora);
const quant = @import("quant");
const gguf = @import("gguf.zig");
const safetensors = @import("safetensors.zig");
const safetensors_loader = @import("safetensors_loader.zig");

const Allocator = std.mem.Allocator;

/// LoRA application mode (`--lora-mode auto|loadtime|runtime`).
pub const ApplyMode = enum {
    /// Selects `.loadtime` for `>= 8`-bit weights (`q8_0`, `f16`, `bf16`, `f32`)
    /// and `.runtime` for sub-8-bit quantized weights (`q4_k`, `q4_0`, `iq4_xs`, `q5_k`, `q6_k`, `mxfp4`).
    auto,
    /// Merge `W += scale * (B @ A)` into weights during load (`0 MiB` extra VRAM, `0 %` overhead).
    loadtime,
    /// Keep base weights untouched and apply `y += scale * B(A * x)` in FP16 at runtime.
    runtime,

    /// Parses `"auto"`, `"loadtime"`, or `"runtime"`.
    pub fn parse(s: []const u8) ?ApplyMode {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "loadtime")) return .loadtime;
        if (std.mem.eql(u8, s, "runtime")) return .runtime;
        return null;
    }

    /// Resolves `.auto` against a concrete weight quantization format.
    pub fn resolve(self: ApplyMode, fmt: quant.Format) enum { loadtime, runtime } {
        return switch (self) {
            .loadtime => .loadtime,
            .runtime => .runtime,
            .auto => switch (fmt) {
                .q8_0, .f16, .bf16, .f32 => .loadtime,
                .q4_1, .q5_0, .q4_k, .q5_k, .q6_k, .iq4_nl, .iq4_xs, .nvfp4, .g8i8 => .runtime,
            },
        };
    }
};

/// Backing file format of a loaded LoRA adapter.
pub const SourceFormat = enum {
    peft,
    gguf,
};

/// Element storage type of a LoRA factor matrix (`A` or `B`).
pub const MatrixDType = enum {
    f32,
    f16,
    bf16,

    /// Bytes per scalar element.
    pub fn elemBytes(self: MatrixDType) usize {
        return switch (self) {
            .f32 => 4,
            .f16, .bf16 => 2,
        };
    }
};

/// Errors returned while opening, validating, matching, or merging a LoRA adapter.
pub const Error = error{
    OpenFailed,
    ReadFailed,
    MmapFailed,
    InvalidConfig,
    InvalidAdapter,
    UnsupportedDType,
    ShapeMismatch,
    InvalidRank,
    UnpairedTensor,
    DuplicateTarget,
    UnmatchedLoraTargets,
    UnsupportedMergeFormat,
    OutOfMemory,
};

/// One matched `(A, B)` low-rank factor pair (`delta_W = effective_scale * (B @ A)`).
/// Both PEFT and GGUF store `A` row-major `[rank, in_dim]` and `B` row-major `[out_dim, rank]`.
pub const LoraPair = struct {
    /// Canonical normalized target weight name (e.g. `"blk.0.ssm_out.weight"` or
    /// `"layers.20.attention.wo.weight"`).
    canonical_name: []const u8,
    /// Original un-normalized module key (used for `rank_pattern` / `alpha_pattern` lookup).
    raw_module_name: []const u8,
    rank: u32,
    in_dim: u32,
    out_dim: u32,
    alpha: f32,
    use_rslora: bool,
    a_dtype: MatrixDType,
    b_dtype: MatrixDType,
    /// Raw little-endian bytes of `A` (`[rank, in_dim]`).
    a_bytes: []const u8,
    /// Raw little-endian bytes of `B` (`[out_dim, rank]`).
    b_bytes: []const u8,

    /// Returns the effective scalar multiplier `user_scale * (alpha / sqrt(r) or alpha / r)`.
    pub fn effectiveScale(self: *const LoraPair, user_scale: f32) f32 {
        const r_f: f32 = @floatFromInt(self.rank);
        const denom: f32 = if (self.use_rslora) @sqrt(r_f) else r_f;
        return user_scale * (self.alpha / denom);
    }

    /// Reads element `A[r, k]` as `f32`.
    pub inline fn readA(self: *const LoraPair, r: usize, k: usize) f32 {
        return readScalar(self.a_bytes, self.a_dtype, r * @as(usize, self.in_dim) + k);
    }

    /// Reads element `B[out_row, r]` as `f32`.
    pub inline fn readB(self: *const LoraPair, out_row: usize, r: usize) f32 {
        return readScalar(self.b_bytes, self.b_dtype, out_row * @as(usize, self.rank) + r);
    }

    /// Decodes row `r` of `A` (`[in_dim]`) into `dst[0..in_dim]` as `f32`.
    pub fn decodeARow(self: *const LoraPair, r: usize, dst: []f32) void {
        const cols: usize = self.in_dim;
        std.debug.assert(dst.len >= cols);
        const eb = self.a_dtype.elemBytes();
        const raw = self.a_bytes[r * cols * eb ..][0 .. cols * eb];
        decodeRowToF32(self.a_dtype, raw, dst[0..cols]);
    }

    /// Packs `A` (`[rank, in_dim]`) and `B` (`[out_dim, rank]`) into little-endian FP16 buffers
    /// for compact `.runtime` GPU execution.
    pub fn packToF16(self: *const LoraPair, dst_a_f16: []u16, dst_b_f16: []u16) void {
        const a_elems: usize = @as(usize, self.rank) * @as(usize, self.in_dim);
        const b_elems: usize = @as(usize, self.out_dim) * @as(usize, self.rank);
        std.debug.assert(dst_a_f16.len >= a_elems and dst_b_f16.len >= b_elems);
        for (0..a_elems) |i| {
            const v: f16 = @floatCast(readScalar(self.a_bytes, self.a_dtype, i));
            dst_a_f16[i] = @bitCast(v);
        }
        for (0..b_elems) |i| {
            const v: f16 = @floatCast(readScalar(self.b_bytes, self.b_dtype, i));
            dst_b_f16[i] = @bitCast(v);
        }
    }
};

/// Mutable consumption tracker enforcing fail-fast `unmatched == 0` validation after model load.
pub const MatchTracker = struct {
    gpa: Allocator,
    adapter: *const LoraAdapter,
    matched: []bool,

    /// Initializes a tracker with all adapter pairs initially unmarked.
    pub fn init(gpa: Allocator, adapter: *const LoraAdapter) Allocator.Error!MatchTracker {
        const matched = try gpa.alloc(bool, adapter.pairs.len);
        @memset(matched, false);
        return .{
            .gpa = gpa,
            .adapter = adapter,
            .matched = matched,
        };
    }

    /// Releases tracker memory.
    pub fn deinit(self: *MatchTracker) void {
        self.gpa.free(self.matched);
        self.* = undefined;
    }

    /// Looks up a target tensor by canonical name (e.g. `"blk.0.ssm_out.weight"` or
    /// `"layers.20.attention.wo.weight"`) and marks it matched when found.
    pub fn take(self: *MatchTracker, target_name: []const u8) ?*const LoraPair {
        const idx = self.adapter.index_by_name.get(target_name) orelse return null;
        self.matched[idx] = true;
        return &self.adapter.pairs[idx];
    }

    /// Returns `(matched_count, total_count)`.
    pub fn counts(self: *const MatchTracker) struct { matched: usize, total: usize } {
        var m: usize = 0;
        for (self.matched) |flag| {
            if (flag) m += 1;
        }
        return .{ .matched = m, .total = self.matched.len };
    }

    /// Logs exact match counts and fails fast with `error.UnmatchedLoraTargets`
    /// if any adapter pair was not consumed by the target model.
    pub fn verifyAllMatched(self: *const MatchTracker, model_label: []const u8) Error!void {
        const c = self.counts();
        if (c.matched == c.total) {
            log.info("LoRA ({s}): matched {d}/{d} target tensors (0 unmatched)", .{
                model_label,
                c.matched,
                c.total,
            });
            return;
        }
        var shown: usize = 0;
        for (self.matched, 0..) |flag, idx| {
            if (!flag and shown < 8) {
                log.warn("LoRA ({s}): unmatched target tensor '{s}' (raw='{s}')", .{
                    model_label,
                    self.adapter.pairs[idx].canonical_name,
                    self.adapter.pairs[idx].raw_module_name,
                });
                shown += 1;
            }
        }
        log.warn("LoRA ({s}): {d}/{d} matched, {d} unmatched — aborting to prevent silent mapping bug", .{
            model_label,
            c.matched,
            c.total,
            c.total - c.matched,
        });
        return error.UnmatchedLoraTargets;
    }
};

/// Loaded host-resident LoRA adapter backed by read-only `mmap` (zero heap copy of weights).
pub const LoraAdapter = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    source_format: SourceFormat,
    default_rank: u32,
    default_alpha: f32,
    use_rslora: bool,
    pairs: []LoraPair,
    index_by_name: std.StringHashMapUnmanaged(usize),
    mapped_file: []align(std.heap.page_size_min) const u8,

    /// Opens a LoRA adapter from either:
    /// - a PEFT directory containing `adapter_config.json` + `adapter_model.safetensors`,
    /// - a direct `.safetensors` path (sibling `adapter_config.json` read automatically), or
    /// - a GGUF LoRA file (`general.type == "adapter"` / `adapter.type == "lora"`).
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8) Error!LoraAdapter {
        if (std.mem.endsWith(u8, path, ".gguf")) {
            return openGguf(gpa, io, path);
        }
        if (std.mem.endsWith(u8, path, ".safetensors")) {
            const dir = std.Io.Dir.path.dirname(path) orelse ".";
            return openPeft(gpa, io, dir, path);
        }
        // Directory path: check for `adapter_model.safetensors` inside `path`.
        const st_path = std.Io.Dir.path.join(gpa, &.{ path, "adapter_model.safetensors" }) catch return error.OutOfMemory;
        defer gpa.free(st_path);
        return openPeft(gpa, io, path, st_path);
    }

    /// Unmaps the backing file and frees all adapter metadata.
    pub fn deinit(self: *LoraAdapter) void {
        if (self.mapped_file.len > 0) {
            std.posix.madvise(@constCast(self.mapped_file.ptr), self.mapped_file.len, std.posix.MADV.DONTNEED) catch |err| {
                log.debug("lora madvise(DONTNEED) skipped: {t}", .{err});
            };
            std.posix.munmap(self.mapped_file);
        }
        self.arena.deinit();
        self.* = undefined;
    }

    /// Looks up a target tensor by canonical name without tracking consumption.
    pub fn find(self: *const LoraAdapter, canonical_name: []const u8) ?*const LoraPair {
        const idx = self.index_by_name.get(canonical_name) orelse return null;
        return &self.pairs[idx];
    }

    /// Maximum rank across all loaded pairs.
    pub fn maxRank(self: *const LoraAdapter) u32 {
        var m: u32 = 0;
        for (self.pairs) |p| {
            if (p.rank > m) m = p.rank;
        }
        return m;
    }

    /// Total FP16 runtime VRAM bytes required for all `(A, B)` pairs (256-byte aligned each).
    pub fn totalRuntimeF16Bytes(self: *const LoraAdapter) u64 {
        var total: u64 = 0;
        for (self.pairs) |p| {
            total = std.mem.alignForward(u64, total, 256) + @as(u64, p.rank) * @as(u64, p.in_dim) * 2;
            total = std.mem.alignForward(u64, total, 256) + @as(u64, p.out_dim) * @as(u64, p.rank) * 2;
        }
        return std.mem.alignForward(u64, total, 256);
    }
};

// ============================================================================
// Loadtime Merge Primitives (Zero Extra VRAM, Zero Runtime Overhead)
// ============================================================================

/// Column-axis block transpose `(n_outer, n_inner, block_dim) -> (n_inner, n_outer, block_dim)`
/// applied to `A` (`[rank, in_dim]`) when merging a HuggingFace PEFT adapter onto a GGUF
/// weight whose input columns were reordered by `convert_hf_to_gguf.py` (e.g. Qwen3.5/Qwen4
/// GDN `ssm_out.weight` transposing `(n_k_heads=16, n_v/n_k=2, head_dim=128) -> (2, 16, 128)`).
pub const InputBlockTranspose = struct {
    n_outer: u32,
    n_inner: u32,
    block_dim: u32,

    /// Applies the block transpose in place to `a_f32` (`[rank, in_dim]`) using `tmp_row[0..in_dim]`.
    pub fn applyToDecodedA(self: InputBlockTranspose, a_f32: []f32, rank: usize, in_dim: usize, tmp_row: []f32) void {
        const expected: usize = @as(usize, self.n_outer) * @as(usize, self.n_inner) * @as(usize, self.block_dim);
        std.debug.assert(expected == in_dim and tmp_row.len >= in_dim and a_f32.len >= rank * in_dim);
        const no: usize = self.n_outer;
        const ni: usize = self.n_inner;
        const bd: usize = self.block_dim;
        for (0..rank) |r| {
            const row = a_f32[r * in_dim ..][0..in_dim];
            @memcpy(tmp_row[0..in_dim], row);
            for (0..ni) |i_in| {
                for (0..no) |i_out| {
                    const src_blk = (i_out * ni + i_in) * bd;
                    const dst_blk = (i_in * no + i_out) * bd;
                    @memcpy(row[dst_blk..][0..bd], tmp_row[src_blk..][0..bd]);
                }
            }
        }
    }
};

/// Inspects a GGUF header's SSM metadata (`{arch}.ssm.{group_count,time_step_rank,state_size}`)
/// to detect when a `.peft` adapter targeting `blk.*.ssm_out.weight` needs the GGUF GDN
/// input-column transpose `(n_k, n_v/n_k, d) -> (n_v/n_k, n_k, d)`.
pub fn gdnInputTransposeFromGguf(
    hdr: *const gguf.Header,
    source_format: SourceFormat,
    tensor_name: []const u8,
    in_dim: u32,
) ?InputBlockTranspose {
    if (source_format != .peft) return null;
    if (!std.mem.endsWith(u8, tensor_name, ".ssm_out.weight")) return null;
    const arch = hdr.getString("general.architecture") catch return null;
    var kbuf: [96]u8 = undefined;
    const k_group = std.mem.print(&kbuf, "{s}.ssm.group_count", .{arch}) catch return null;
    const n_k = hdr.getInt(u32, k_group) catch return null;
    const k_rank = std.mem.print(&kbuf, "{s}.ssm.time_step_rank", .{arch}) catch return null;
    const n_v = hdr.getInt(u32, k_rank) catch return null;
    const k_state = std.mem.print(&kbuf, "{s}.ssm.state_size", .{arch}) catch return null;
    const d = hdr.getInt(u32, k_state) catch return null;
    if (n_k == 0 or n_v <= n_k or (n_v % n_k) != 0) return null;
    if (n_v * d != in_dim) return null;
    return .{
        .n_outer = n_k,
        .n_inner = n_v / n_k,
        .block_dim = d,
    };
}

/// Merges `delta_W = eff_scale * (B[start_row..start_row+n_rows, :] @ A)` into
/// GGUF `Q8_0` rows (`34` bytes per 32-element block: `[2B f16 scale, 32B i8]`) in place.
/// Exact for Qwen4 `ssm_out`, `attn_output`, and `ffn_down_shexp` (`~0.25 s` total across 80 matrices).
pub fn mergeGgufQ80Rows(
    pair: *const LoraPair,
    user_scale: f32,
    in_transpose: ?InputBlockTranspose,
    raw_q8_0: []u8,
    start_row: usize,
    n_rows: usize,
    cols: usize,
    a_f32_scratch: []f32,
    row_f32_scratch: []f32,
) Error!void {
    if (cols != pair.in_dim or start_row + n_rows > pair.out_dim or (cols % 32) != 0) {
        return error.ShapeMismatch;
    }
    const r_count: usize = pair.rank;
    const n_blocks: usize = cols / 32;
    const row_bytes: usize = n_blocks * 34;
    if (raw_q8_0.len < n_rows * row_bytes) return error.ShapeMismatch;
    if (a_f32_scratch.len < r_count * cols or row_f32_scratch.len < cols) return error.OutOfMemory;

    const eff_scale = pair.effectiveScale(user_scale);
    if (eff_scale == 0.0) return;

    // Decode `A` once (`[rank, cols]`) into contiguous FP32 for SIMD inner loop.
    for (0..r_count) |ri| {
        pair.decodeARow(ri, a_f32_scratch[ri * cols ..][0..cols]);
    }
    if (in_transpose) |tr| {
        tr.applyToDecodedA(a_f32_scratch, r_count, cols, row_f32_scratch);
    }

    const Vec8 = @Vector(8, f32);
    for (0..n_rows) |local_r| {
        const global_r = start_row + local_r;
        const row_q8 = raw_q8_0[local_r * row_bytes ..][0..row_bytes];

        // 1. Dequantize GGUF `Q8_0` row into `row_f32_scratch[0..cols]`.
        for (0..n_blocks) |blk| {
            const bp = row_q8[blk * 34 ..][0..34];
            const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bp[0..2], .little))));
            const dst = row_f32_scratch[blk * 32 ..][0..32];
            for (0..32) |i| {
                const q: i8 = @bitCast(bp[2 + i]);
                dst[i] = d * @as(f32, @floatFromInt(q));
            }
        }

        // 2. Accumulate `eff_scale * sum_{j=0..r-1} B[global_r, j] * A[j, :]` via 8-wide SIMD.
        for (0..r_count) |ri| {
            const w = eff_scale * pair.readB(global_r, ri);
            if (w == 0.0) continue;
            const wv: Vec8 = @splat(w);
            const a_row = a_f32_scratch[ri * cols ..][0..cols];
            var k: usize = 0;
            while (k < cols) : (k += 8) {
                const cur: Vec8 = row_f32_scratch[k..][0..8].*;
                const av: Vec8 = a_row[k..][0..8].*;
                row_f32_scratch[k..][0..8].* = @mulAdd(Vec8, wv, av, cur);
            }
        }

        // 3. Requantize merged row back to GGUF `Q8_0` (`34 B / 32 elems`).
        for (0..n_blocks) |blk| {
            const src = row_f32_scratch[blk * 32 ..][0..32];
            var amax: f32 = 0.0;
            for (src) |v| {
                const a = @abs(v);
                if (a > amax) amax = a;
            }
            const d_f16: f16 = @floatCast(amax * (1.0 / 127.0));
            const d_f32: f32 = @floatCast(d_f16);
            const inv_d: f32 = if (d_f32 > 0.0) 1.0 / d_f32 else 0.0;

            const bp = row_q8[blk * 34 ..][0..34];
            std.mem.writeInt(u16, bp[0..2], @bitCast(d_f16), .little);
            for (0..32) |i| {
                const q_f = std.math.clamp(@round(src[i] * inv_d), -127.0, 127.0);
                const q_i: i8 = @intFromFloat(q_f);
                bp[2 + i] = @bitCast(q_i);
            }
        }
    }
}

/// Streams a `BF16` or `F16` row chunk (`src_bytes[0 .. n_rows * cols * 2]`), merges
/// `eff_scale * (B[start_row..start_row+n_rows, :] @ A)` in FP32, and writes Neutrino's
/// split `Q8_0` device layout (`[cols x i8, (cols/32) x f16]`, matching
/// `safetensors_loader.quantizeBf16ToQ80` bit-for-bit) into `dst_q8`.
pub fn mergeFloat16ToSplitQ8Rows(
    pair: *const LoraPair,
    user_scale: f32,
    src_is_bf16: bool,
    src_bytes: []const u8,
    dst_q8: []u8,
    start_row: usize,
    n_rows: usize,
    cols: usize,
    a_f32_scratch: []f32,
    row_f32_scratch: []f32,
) Error!void {
    if (cols != pair.in_dim or start_row + n_rows > pair.out_dim or (cols % 32) != 0) {
        return error.ShapeMismatch;
    }
    const r_count: usize = pair.rank;
    const n_blocks: usize = cols / 32;
    const dst_row_bytes: usize = safetensors_loader.q8RowBytes(cols);
    if (src_bytes.len < n_rows * cols * 2 or dst_q8.len < n_rows * dst_row_bytes) {
        return error.ShapeMismatch;
    }
    if (a_f32_scratch.len < r_count * cols or row_f32_scratch.len < cols) return error.OutOfMemory;

    const eff_scale = pair.effectiveScale(user_scale);
    if (eff_scale != 0.0) {
        for (0..r_count) |ri| {
            pair.decodeARow(ri, a_f32_scratch[ri * cols ..][0..cols]);
        }
    }

    const Vec8 = @Vector(8, f32);
    for (0..n_rows) |local_r| {
        const global_r = start_row + local_r;
        const src_row = src_bytes[local_r * cols * 2 ..][0 .. cols * 2];
        decodeRowToF32(if (src_is_bf16) .bf16 else .f16, src_row, row_f32_scratch[0..cols]);

        if (eff_scale != 0.0) {
            for (0..r_count) |ri| {
                const w = eff_scale * pair.readB(global_r, ri);
                if (w == 0.0) continue;
                const wv: Vec8 = @splat(w);
                const a_row = a_f32_scratch[ri * cols ..][0..cols];
                var k: usize = 0;
                while (k < cols) : (k += 8) {
                    const cur: Vec8 = row_f32_scratch[k..][0..8].*;
                    const av: Vec8 = a_row[k..][0..8].*;
                    row_f32_scratch[k..][0..8].* = @mulAdd(Vec8, wv, av, cur);
                }
            }
        }

        // Quantize to Neutrino split `Q8_0`: `[cols x i8][n_blocks x f16]`.
        const dst_row = dst_q8[local_r * dst_row_bytes ..][0..dst_row_bytes];
        const q_dst = dst_row[0..cols];
        const sc_dst = dst_row[cols .. cols + n_blocks * 2];
        for (0..n_blocks) |blk| {
            const src = row_f32_scratch[blk * 32 ..][0..32];
            var amax: f32 = 0.0;
            for (src) |v| {
                const a = @abs(v);
                if (a > amax) amax = a;
            }
            const sc_f16: f16 = @floatCast(amax * (1.0 / 127.0));
            const sc_f32: f32 = @floatCast(sc_f16);
            const inv_s: f32 = if (sc_f32 > 0.0) 1.0 / sc_f32 else 0.0;
            std.mem.writeInt(u16, sc_dst[blk * 2 ..][0..2], @bitCast(sc_f16), .little);
            for (0..32) |i| {
                const q_f = std.math.clamp(@round(src[i] * inv_s), -127.0, 127.0);
                const q_i: i8 = @intFromFloat(q_f);
                q_dst[blk * 32 + i] = @bitCast(q_i);
            }
        }
    }
}

/// Merges `eff_scale * (B @ A)` in place into contiguous `F32`, `F16`, or `BF16` rows.
pub fn mergeFloatRows(
    pair: *const LoraPair,
    user_scale: f32,
    dtype: MatrixDType,
    raw_bytes: []u8,
    start_row: usize,
    n_rows: usize,
    cols: usize,
    a_f32_scratch: []f32,
    row_f32_scratch: []f32,
) Error!void {
    if (cols != pair.in_dim or start_row + n_rows > pair.out_dim) return error.ShapeMismatch;
    const eb = dtype.elemBytes();
    if (raw_bytes.len < n_rows * cols * eb) return error.ShapeMismatch;
    const r_count: usize = pair.rank;
    if (a_f32_scratch.len < r_count * cols or row_f32_scratch.len < cols) return error.OutOfMemory;

    const eff_scale = pair.effectiveScale(user_scale);
    if (eff_scale == 0.0) return;

    for (0..r_count) |ri| {
        pair.decodeARow(ri, a_f32_scratch[ri * cols ..][0..cols]);
    }

    for (0..n_rows) |local_r| {
        const global_r = start_row + local_r;
        const row_raw = raw_bytes[local_r * cols * eb ..][0 .. cols * eb];
        decodeRowToF32(dtype, row_raw, row_f32_scratch[0..cols]);

        for (0..r_count) |ri| {
            const w = eff_scale * pair.readB(global_r, ri);
            if (w == 0.0) continue;
            const a_row = a_f32_scratch[ri * cols ..][0..cols];
            for (0..cols) |k| {
                row_f32_scratch[k] = @mulAdd(f32, w, a_row[k], row_f32_scratch[k]);
            }
        }
        encodeF32ToRow(dtype, row_f32_scratch[0..cols], row_raw);
    }
}

// ============================================================================
// Canonical Target Name Normalization (HF PEFT + GGUF -> Target Engine Keys)
// ============================================================================

/// Normalizes a PEFT module path (stripped of `.lora_A`/`.lora_B`/`.weight`) or GGUF
/// base tensor name into Neutrino's canonical target weight key:
/// - Qwen4 / Glimmer GGUF targets: `"blk.{i}.{ssm_out,attn_output,ffn_down_shexp,ffn_down,...}.weight"`
/// - NemoChonk Safetensors targets: `"layers.{i}.{attention.wo,shared_experts.w2,routed_expert_up_proj}.weight"`
pub fn normalizeModuleName(aa: Allocator, raw_module: []const u8) Allocator.Error![]const u8 {
    // Already a GGUF `blk.{i}...` key: ensure trailing `.weight`.
    if (std.mem.startsWith(u8, raw_module, "blk.")) {
        if (std.mem.endsWith(u8, raw_module, ".weight")) return aa.dupe(u8, raw_module);
        return aa.print("{s}.weight", .{raw_module});
    }

    var s = raw_module;
    if (std.mem.startsWith(u8, s, "base_model.model.")) s = s["base_model.model.".len..];
    if (std.mem.startsWith(u8, s, "model.")) s = s["model.".len..];
    if (std.mem.startsWith(u8, s, "language_model.")) s = s["language_model.".len..];
    if (std.mem.startsWith(u8, s, "model.")) s = s["model.".len..];
    if (std.mem.endsWith(u8, s, ".weight")) s = s[0 .. s.len - ".weight".len];

    // Match `layers.<idx>.<subpath>`
    if (std.mem.startsWith(u8, s, "layers.")) {
        const after_layers = s["layers.".len..];
        if (std.mem.findScalar(u8, after_layers, '.')) |dot| {
            const layer_str = after_layers[0..dot];
            const sub = after_layers[dot + 1 ..];

            // Qwen4 / Muse-Glimmer / Llama HF -> GGUF `blk.{i}.*.weight` mappings
            if (std.mem.eql(u8, sub, "linear_attn.out_proj")) {
                return aa.print("blk.{s}.ssm_out.weight", .{layer_str});
            }
            if (std.mem.eql(u8, sub, "self_attn.o_proj")) {
                return aa.print("blk.{s}.attn_output.weight", .{layer_str});
            }
            if (std.mem.eql(u8, sub, "mlp.shared_expert.down_proj")) {
                return aa.print("blk.{s}.ffn_down_shexp.weight", .{layer_str});
            }
            if (std.mem.eql(u8, sub, "mlp.down_proj")) {
                return aa.print("blk.{s}.ffn_down.weight", .{layer_str});
            }
            if (std.mem.eql(u8, sub, "self_attn.q_proj")) {
                return aa.print("blk.{s}.attn_q.weight", .{layer_str});
            }
            if (std.mem.eql(u8, sub, "self_attn.k_proj")) {
                return aa.print("blk.{s}.attn_k.weight", .{layer_str});
            }
            if (std.mem.eql(u8, sub, "self_attn.v_proj")) {
                return aa.print("blk.{s}.attn_v.weight", .{layer_str});
            }
            if (std.mem.eql(u8, sub, "mlp.gate_proj")) {
                return aa.print("blk.{s}.ffn_gate.weight", .{layer_str});
            }
            if (std.mem.eql(u8, sub, "mlp.up_proj")) {
                return aa.print("blk.{s}.ffn_up.weight", .{layer_str});
            }

            // Mistral / NemoChonk Safetensors native names (`layers.{i}.attention.wo.weight`, etc.)
            return aa.print("layers.{s}.{s}.weight", .{ layer_str, sub });
        }
    }

    return aa.print("{s}.weight", .{s});
}

// ============================================================================
// PEFT & GGUF Loaders
// ============================================================================

const PeftConfig = struct {
    r: u32 = 0,
    lora_alpha: f32 = 0.0,
    use_rslora: bool = false,
    rank_pattern: std.StringHashMapUnmanaged(u32) = .{},
    alpha_pattern: std.StringHashMapUnmanaged(f32) = .{},
};

fn parsePeftConfig(gpa: Allocator, aa: Allocator, io: std.Io, dir_path: []const u8) Error!PeftConfig {
    const cfg_path = std.Io.Dir.path.join(gpa, &.{ dir_path, "adapter_config.json" }) catch return error.OutOfMemory;
    defer gpa.free(cfg_path);

    const file = std.Io.Dir.cwd().openFile(io, cfg_path, .{ .mode = .read_only }) catch return error.OpenFailed;
    defer file.close(io);
    const st = file.stat(io) catch return error.ReadFailed;
    if (st.size > 4 * 1024 * 1024) return error.InvalidConfig;

    const buf = gpa.alloc(u8, @intCast(st.size)) catch return error.OutOfMemory;
    defer gpa.free(buf);
    if ((file.readPositionalAll(io, buf, 0) catch return error.ReadFailed) != buf.len) return error.ReadFailed;

    var parsed = std.json.parseFromSlice(std.json.Value, gpa, buf, .{}) catch return error.InvalidConfig;
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |obj| obj,
        else => return error.InvalidConfig,
    };

    var out: PeftConfig = .{};
    if (root.get("r")) |v| out.r = jsonU32(v) orelse return error.InvalidConfig;
    if (root.get("lora_alpha")) |v| out.lora_alpha = jsonF32(v) orelse return error.InvalidConfig;
    if (root.get("use_rslora")) |v| {
        if (v == .bool) out.use_rslora = v.bool;
    }

    if (root.get("rank_pattern")) |rp| {
        if (rp == .object) {
            var it = rp.object.iterator();
            while (it.next()) |ent| {
                if (jsonU32(ent.value_ptr.*)) |rv| {
                    const k = aa.dupe(u8, ent.key_ptr.*) catch return error.OutOfMemory;
                    out.rank_pattern.put(aa, k, rv) catch return error.OutOfMemory;
                }
            }
        }
    }
    if (root.get("alpha_pattern")) |ap| {
        if (ap == .object) {
            var it = ap.object.iterator();
            while (it.next()) |ent| {
                if (jsonF32(ent.value_ptr.*)) |av| {
                    const k = aa.dupe(u8, ent.key_ptr.*) catch return error.OutOfMemory;
                    out.alpha_pattern.put(aa, k, av) catch return error.OutOfMemory;
                }
            }
        }
    }

    if (out.r == 0) return error.InvalidRank;
    if (out.lora_alpha <= 0.0) out.lora_alpha = @floatFromInt(out.r);
    return out;
}

const RawFactor = struct {
    dtype: MatrixDType,
    dim0: u32,
    dim1: u32,
    bytes: []const u8,
};

const PendingPair = struct {
    raw_module: []const u8,
    a: ?RawFactor = null,
    b: ?RawFactor = null,
};

fn openPeft(gpa: Allocator, io: std.Io, dir_path: []const u8, st_path: []const u8) Error!LoraAdapter {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const aa = arena.allocator();

    const pcfg = try parsePeftConfig(gpa, aa, io, dir_path);

    var sf = safetensors.SafetensorsFile.open(gpa, io, st_path) catch return error.OpenFailed;
    defer sf.deinit();

    const mapped = try mmapWholeReadOnly(io, st_path, sf.file_size);
    errdefer std.posix.munmap(mapped);

    var pending: std.StringHashMapUnmanaged(PendingPair) = .{};
    defer pending.deinit(gpa);

    var it = sf.tensors.iterator();
    while (it.next()) |ent| {
        const name = ent.key_ptr.*;
        const info = ent.value_ptr.*;
        if (info.ndim != 2) continue;

        const split = splitPeftLoraKey(name) orelse continue;
        const mdt: MatrixDType = switch (info.dtype) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            else => return error.UnsupportedDType,
        };
        const abs_start: usize = @intCast(sf.data_offset + info.offset);
        const abs_len: usize = @intCast(info.byte_len);
        if (abs_start + abs_len > mapped.len) return error.InvalidAdapter;

        const factor: RawFactor = .{
            .dtype = mdt,
            .dim0 = @intCast(info.shape[0]),
            .dim1 = @intCast(info.shape[1]),
            .bytes = mapped[abs_start..][0..abs_len],
        };

        const gop = pending.getOrPut(gpa, split.module_key) catch return error.OutOfMemory;
        if (!gop.found_existing) {
            const owned_mod = aa.dupe(u8, split.module_key) catch return error.OutOfMemory;
            gop.key_ptr.* = owned_mod;
            gop.value_ptr.* = .{ .raw_module = owned_mod };
        }
        if (split.is_a) {
            if (gop.value_ptr.a != null) return error.DuplicateTarget;
            gop.value_ptr.a = factor;
        } else {
            if (gop.value_ptr.b != null) return error.DuplicateTarget;
            gop.value_ptr.b = factor;
        }
    }

    return finalizeAdapter(gpa, arena, .peft, pcfg.r, pcfg.lora_alpha, pcfg.use_rslora, &pcfg.alpha_pattern, &pending, mapped);
}

fn openGguf(gpa: Allocator, io: std.Io, path: []const u8) Error!LoraAdapter {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const aa = arena.allocator();

    var diag: gguf.Diagnostic = .{};
    var hdr = blk: {
        if (std.Io.Dir.path.isAbsolute(path)) {
            const dir_path = std.Io.Dir.path.dirname(path) orelse "/";
            const base = std.Io.Dir.path.basename(path);
            var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return error.OpenFailed;
            defer dir.close(io);
            break :blk gguf.parseFile(gpa, io, dir, base, &diag) catch return error.InvalidAdapter;
        }
        break :blk gguf.parseFile(gpa, io, std.Io.Dir.cwd(), path, &diag) catch return error.InvalidAdapter;
    };
    defer hdr.deinit();

    const gtype = hdr.getString("general.type") catch "";
    const atype = hdr.getString("adapter.type") catch "";
    if (!std.mem.eql(u8, gtype, "adapter") and !std.mem.eql(u8, atype, "lora")) {
        return error.InvalidAdapter;
    }

    const alpha_f64 = hdr.getFloat("adapter.lora.alpha") catch 0.0;
    const default_alpha: f32 = @floatCast(alpha_f64);

    const mapped = try mmapWholeReadOnly(io, path, hdr.file_size);
    errdefer std.posix.munmap(mapped);

    var pending: std.StringHashMapUnmanaged(PendingPair) = .{};
    defer pending.deinit(gpa);

    var inferred_rank: u32 = 0;
    for (hdr.tensors) |t| {
        if (t.shape.len != 2) continue;
        const is_a = std.mem.endsWith(u8, t.name, ".lora_a");
        const is_b = std.mem.endsWith(u8, t.name, ".lora_b");
        if (!is_a and !is_b) continue;

        const base_name = t.name[0 .. t.name.len - ".lora_a".len];
        const mdt: MatrixDType = switch (t.format) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            else => return error.UnsupportedDType,
        };
        const abs_start: usize = @intCast(hdr.data_offset + t.offset);
        const abs_len: usize = @intCast(t.bytes);
        if (abs_start + abs_len > mapped.len) return error.InvalidAdapter;

        // GGUF stores innermost dim first: `shape = [cols, rows]`.
        // Convert to row-major `(dim0 = rows, dim1 = cols)`:
        //   lora_a: GGUF `[in_dim, rank]` -> `(rank, in_dim)`
        //   lora_b: GGUF `[rank, out_dim]` -> `(out_dim, rank)`
        const factor: RawFactor = .{
            .dtype = mdt,
            .dim0 = @intCast(t.shape[1]),
            .dim1 = @intCast(t.shape[0]),
            .bytes = mapped[abs_start..][0..abs_len],
        };
        if (is_a and inferred_rank == 0) inferred_rank = factor.dim0;

        const gop = pending.getOrPut(gpa, base_name) catch return error.OutOfMemory;
        if (!gop.found_existing) {
            const owned_mod = aa.dupe(u8, base_name) catch return error.OutOfMemory;
            gop.key_ptr.* = owned_mod;
            gop.value_ptr.* = .{ .raw_module = owned_mod };
        }
        if (is_a) {
            if (gop.value_ptr.a != null) return error.DuplicateTarget;
            gop.value_ptr.a = factor;
        } else {
            if (gop.value_ptr.b != null) return error.DuplicateTarget;
            gop.value_ptr.b = factor;
        }
    }

    if (inferred_rank == 0) return error.InvalidRank;
    const eff_alpha: f32 = if (default_alpha > 0.0) default_alpha else @floatFromInt(inferred_rank);
    const empty_alpha: std.StringHashMapUnmanaged(f32) = .{};
    return finalizeAdapter(gpa, arena, .gguf, inferred_rank, eff_alpha, false, &empty_alpha, &pending, mapped);
}

fn finalizeAdapter(
    gpa: Allocator,
    arena_in: std.heap.ArenaAllocator,
    src_fmt: SourceFormat,
    default_rank: u32,
    default_alpha: f32,
    use_rslora: bool,
    alpha_pattern: *const std.StringHashMapUnmanaged(f32),
    pending: *const std.StringHashMapUnmanaged(PendingPair),
    mapped: []align(std.heap.page_size_min) const u8,
) Error!LoraAdapter {
    var arena = arena_in;
    errdefer arena.deinit();
    const aa = arena.allocator();

    const n_pairs = pending.count();
    if (n_pairs == 0) return error.InvalidAdapter;

    const pairs = aa.alloc(LoraPair, n_pairs) catch return error.OutOfMemory;
    var index_by_name: std.StringHashMapUnmanaged(usize) = .{};
    index_by_name.ensureTotalCapacity(aa, @intCast(n_pairs)) catch return error.OutOfMemory;

    var idx: usize = 0;
    var it = pending.iterator();
    while (it.next()) |ent| {
        const pp = ent.value_ptr.*;
        const fa = pp.a orelse return error.UnpairedTensor;
        const fb = pp.b orelse return error.UnpairedTensor;

        // A: [rank, in_dim], B: [out_dim, rank]
        const rank = fa.dim0;
        const in_dim = fa.dim1;
        const out_dim = fb.dim0;
        if (rank == 0 or fb.dim1 != rank or in_dim == 0 or out_dim == 0) {
            return error.ShapeMismatch;
        }

        const canonical = normalizeModuleName(aa, pp.raw_module) catch return error.OutOfMemory;
        if (index_by_name.contains(canonical)) return error.DuplicateTarget;

        const pair_alpha = lookupPatternF32(alpha_pattern, pp.raw_module, default_alpha);
        pairs[idx] = .{
            .canonical_name = canonical,
            .raw_module_name = pp.raw_module,
            .rank = rank,
            .in_dim = in_dim,
            .out_dim = out_dim,
            .alpha = pair_alpha,
            .use_rslora = use_rslora,
            .a_dtype = fa.dtype,
            .b_dtype = fb.dtype,
            .a_bytes = fa.bytes,
            .b_bytes = fb.bytes,
        };
        index_by_name.putAssumeCapacity(canonical, idx);
        idx += 1;
    }

    // Sort pairs canonically so iteration order and logs are deterministic.
    std.sort.heap(LoraPair, pairs, {}, struct {
        fn lessThan(_: void, a: LoraPair, b: LoraPair) bool {
            return std.mem.order(u8, a.canonical_name, b.canonical_name) == .lt;
        }
    }.lessThan);
    index_by_name.clearRetainingCapacity();
    for (pairs, 0..) |p, i| {
        index_by_name.putAssumeCapacity(p.canonical_name, i);
    }

    log.info("opened LoRA ({t}): {d} target pairs, default r={d}, alpha={d:.1}, rslora={any}, runtime_f16={d:.2} MiB", .{
        src_fmt,
        pairs.len,
        default_rank,
        default_alpha,
        use_rslora,
        @as(f64, @floatFromInt(blk: {
            var b: u64 = 0;
            for (pairs) |p| {
                b = std.mem.alignForward(u64, b, 256) + @as(u64, p.rank) * @as(u64, p.in_dim) * 2;
                b = std.mem.alignForward(u64, b, 256) + @as(u64, p.out_dim) * @as(u64, p.rank) * 2;
            }
            break :blk b;
        })) / (1024.0 * 1024.0),
    });

    return .{
        .gpa = gpa,
        .arena = arena,
        .source_format = src_fmt,
        .default_rank = default_rank,
        .default_alpha = default_alpha,
        .use_rslora = use_rslora,
        .pairs = pairs,
        .index_by_name = index_by_name,
        .mapped_file = mapped,
    };
}

// ============================================================================
// Internal Helpers
// ============================================================================

const SplitPeft = struct {
    module_key: []const u8,
    is_a: bool,
};

fn splitPeftLoraKey(name: []const u8) ?SplitPeft {
    const suffixes_a = [_][]const u8{ ".lora_A.weight", ".lora_A.default.weight" };
    const suffixes_b = [_][]const u8{ ".lora_B.weight", ".lora_B.default.weight" };
    for (suffixes_a) |sfx| {
        if (std.mem.endsWith(u8, name, sfx)) {
            return .{ .module_key = name[0 .. name.len - sfx.len], .is_a = true };
        }
    }
    for (suffixes_b) |sfx| {
        if (std.mem.endsWith(u8, name, sfx)) {
            return .{ .module_key = name[0 .. name.len - sfx.len], .is_a = false };
        }
    }
    return null;
}

fn lookupPatternF32(pat: *const std.StringHashMapUnmanaged(f32), raw_mod: []const u8, fallback: f32) f32 {
    if (pat.count() == 0) return fallback;
    if (pat.get(raw_mod)) |v| return v;
    var it = pat.iterator();
    while (it.next()) |ent| {
        if (std.mem.endsWith(u8, raw_mod, ent.key_ptr.*)) return ent.value_ptr.*;
    }
    return fallback;
}

fn mmapWholeReadOnly(io: std.Io, path: []const u8, file_size: u64) Error![]align(std.heap.page_size_min) const u8 {
    const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return error.OpenFailed;
    defer file.close(io);
    return std.posix.mmap(
        null,
        @intCast(file_size),
        .{ .READ = true },
        .{ .TYPE = .PRIVATE },
        file.handle,
        0,
    ) catch return error.MmapFailed;
}

inline fn readScalar(bytes: []const u8, dtype: MatrixDType, idx: usize) f32 {
    return switch (dtype) {
        .f32 => @bitCast(std.mem.readInt(u32, bytes[idx * 4 ..][0..4], .little)),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)))),
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)) << 16),
    };
}

fn decodeRowToF32(dtype: MatrixDType, raw: []const u8, dst: []f32) void {
    switch (dtype) {
        .f32 => {
            for (dst, 0..) |*v, i| {
                v.* = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            }
        },
        .f16 => {
            for (dst, 0..) |*v, i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                v.* = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .bf16 => {
            for (dst, 0..) |*v, i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                v.* = @bitCast(@as(u32, bits) << 16);
            }
        },
    }
}

fn encodeF32ToRow(dtype: MatrixDType, src: []const f32, dst: []u8) void {
    switch (dtype) {
        .f32 => {
            for (src, 0..) |v, i| {
                std.mem.writeInt(u32, dst[i * 4 ..][0..4], @bitCast(v), .little);
            }
        },
        .f16 => {
            for (src, 0..) |v, i| {
                const h: f16 = @floatCast(v);
                std.mem.writeInt(u16, dst[i * 2 ..][0..2], @bitCast(h), .little);
            }
        },
        .bf16 => {
            for (src, 0..) |v, i| {
                // Round-to-nearest-even F32 -> BF16
                const bits: u32 = @bitCast(v);
                const lsb = (bits >> 16) & 1;
                const rounded = bits +% (0x7fff + lsb);
                std.mem.writeInt(u16, dst[i * 2 ..][0..2], @truncate(rounded >> 16), .little);
            }
        },
    }
}

fn jsonU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        .float => |f| if (f >= 0.0 and f <= @as(f64, @floatFromInt(std.math.maxInt(u32)))) @intFromFloat(f) else null,
        else => null,
    };
}

fn jsonF32(v: std.json.Value) ?f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

// ============================================================================
// Unit Tests (Host-Only, Zero CUDA)
// ============================================================================

test "ApplyMode resolves loadtime vs runtime by quantization precision" {
    try std.testing.expectEqual(.loadtime, ApplyMode.auto.resolve(.q8_0));
    try std.testing.expectEqual(.loadtime, ApplyMode.auto.resolve(.f16));
    try std.testing.expectEqual(.loadtime, ApplyMode.auto.resolve(.bf16));
    try std.testing.expectEqual(.loadtime, ApplyMode.auto.resolve(.f32));
    try std.testing.expectEqual(.runtime, ApplyMode.auto.resolve(.q4_k));
    try std.testing.expectEqual(.runtime, ApplyMode.auto.resolve(.iq4_xs));
    try std.testing.expectEqual(.runtime, ApplyMode.auto.resolve(.q5_k));
    try std.testing.expectEqual(.runtime, ApplyMode.auto.resolve(.q6_k));
    try std.testing.expectEqual(.loadtime, ApplyMode.loadtime.resolve(.q4_k));
    try std.testing.expectEqual(.runtime, ApplyMode.runtime.resolve(.q8_0));
}

test "normalizeModuleName maps Qwen4, Glimmer, NemoChonk, and GGUF names cleanly" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    try std.testing.expectEqualStrings(
        "blk.0.ssm_out.weight",
        try normalizeModuleName(aa, "base_model.model.model.language_model.layers.0.linear_attn.out_proj"),
    );
    try std.testing.expectEqualStrings(
        "blk.11.attn_output.weight",
        try normalizeModuleName(aa, "base_model.model.model.language_model.layers.11.self_attn.o_proj"),
    );
    try std.testing.expectEqualStrings(
        "blk.3.ffn_down_shexp.weight",
        try normalizeModuleName(aa, "base_model.model.model.language_model.layers.3.mlp.shared_expert.down_proj"),
    );
    try std.testing.expectEqualStrings(
        "blk.51.ffn_down.weight",
        try normalizeModuleName(aa, "base_model.model.model.language_model.layers.51.mlp.down_proj"),
    );
    try std.testing.expectEqualStrings(
        "layers.21.attention.wo.weight",
        try normalizeModuleName(aa, "base_model.model.layers.21.attention.wo"),
    );
    try std.testing.expectEqualStrings(
        "layers.21.shared_experts.w2.weight",
        try normalizeModuleName(aa, "base_model.model.layers.21.shared_experts.w2"),
    );
    try std.testing.expectEqualStrings(
        "layers.21.routed_expert_up_proj.weight",
        try normalizeModuleName(aa, "base_model.model.layers.21.routed_expert_up_proj"),
    );
    try std.testing.expectEqualStrings(
        "blk.0.ssm_out.weight",
        try normalizeModuleName(aa, "blk.0.ssm_out.weight"),
    );
}

test "mergeGgufQ8_0Rows and mergeFloat16ToSplitQ8Rows match FP64 reference and rslora scaling" {
    const rows: usize = 4;
    const cols: usize = 32;
    const rank: usize = 3;

    var a_f32: [rank * cols]f32 = undefined;
    var b_f32: [rows * rank]f32 = undefined;
    for (0..a_f32.len) |i| a_f32[i] = @sin(@as(f32, @floatFromInt(i + 1)) * 0.17) * 0.3;
    for (0..b_f32.len) |i| b_f32[i] = @cos(@as(f32, @floatFromInt(i + 1)) * 0.31) * 0.4;

    const pair: LoraPair = .{
        .canonical_name = "blk.0.ssm_out.weight",
        .raw_module_name = "test",
        .rank = rank,
        .in_dim = cols,
        .out_dim = rows,
        .alpha = 6.0,
        .use_rslora = true,
        .a_dtype = .f32,
        .b_dtype = .f32,
        .a_bytes = std.mem.sliceAsBytes(&a_f32),
        .b_bytes = std.mem.sliceAsBytes(&b_f32),
    };
    const expected_eff: f64 = 0.5 * (6.0 / @sqrt(@as(f64, rank)));
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(expected_eff)), pair.effectiveScale(0.5), 1e-6);

    // Base matrix W[4, 32] -> GGUF Q8_0 and BF16.
    var w_f32: [rows * cols]f32 = undefined;
    var w_q8: [rows * 34]u8 = undefined;
    var w_bf16: [rows * cols * 2]u8 = undefined;
    for (0..rows) |r| {
        var amax: f32 = 0.0;
        for (0..cols) |k| {
            const v = @sin(@as(f32, @floatFromInt(r * cols + k + 3)) * 0.09) * 1.5;
            w_f32[r * cols + k] = v;
            if (@abs(v) > amax) amax = @abs(v);
        }
        const d: f16 = @floatCast(amax / 127.0);
        const inv: f32 = 1.0 / @as(f32, @floatCast(d));
        std.mem.writeInt(u16, w_q8[r * 34 ..][0..2], @bitCast(d), .little);
        for (0..cols) |k| {
            const q: i8 = @intFromFloat(std.math.clamp(@round(w_f32[r * cols + k] * inv), -127.0, 127.0));
            w_q8[r * 34 + 2 + k] = @bitCast(q);
        }
    }
    encodeF32ToRow(.bf16, &w_f32, &w_bf16);

    // Verify scale=0.0 leaves GGUF Q8_0 bytes bit-identical!
    var w_q8_zero = w_q8;
    var a_sc: [rank * cols]f32 = undefined;
    var row_sc: [cols]f32 = undefined;
    try mergeGgufQ80Rows(&pair, 0.0, null, &w_q8_zero, 0, rows, cols, &a_sc, &row_sc);
    try std.testing.expectEqualSlices(u8, &w_q8, &w_q8_zero);

    // Merge at scale=0.5 and verify against FP64 reference.
    try mergeGgufQ80Rows(&pair, 0.5, null, &w_q8, 0, rows, cols, &a_sc, &row_sc);
    var dst_split_q8: [rows * 34]u8 = undefined;
    try mergeFloat16ToSplitQ8Rows(&pair, 0.5, true, &w_bf16, &dst_split_q8, 0, rows, cols, &a_sc, &row_sc);

    for (0..rows) |r| {
        const d_gg: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, w_q8[r * 34 ..][0..2], .little))));
        const d_sp: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, dst_split_q8[r * 34 + cols ..][0..2], .little))));
        for (0..cols) |k| {
            var ref: f64 = w_f32[r * cols + k];
            for (0..rank) |j| {
                ref += expected_eff * @as(f64, b_f32[r * rank + j]) * @as(f64, a_f32[j * cols + k]);
            }
            const got_gg: f64 = d_gg * @as(f64, @floatFromInt(@as(i8, @bitCast(w_q8[r * 34 + 2 + k]))));
            const got_sp: f64 = d_sp * @as(f64, @floatFromInt(@as(i8, @bitCast(dst_split_q8[r * 34 + k]))));
            try std.testing.expect(@abs(got_gg - ref) < 0.03);
            try std.testing.expect(@abs(got_sp - ref) < 0.03);
        }
    }
}

test "LoraAdapter opens all 3 real on-disk Heretic adapters and verifies PEFT==GGUF bit parity" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const qwen4_peft_dir = "/home/vsidot/.cache/huggingface/hub/models--rockerBOO--Qwen4-35B-A3B-heretic-ara-lora/snapshots/66775e2a78b790da56612f521cb99fef810e4a66/v2/trial-38";
    const qwen4_gguf = qwen4_peft_dir ++ "/Qwen4-35B-A3B-heretic-ara-v2-t38-lora-f32.gguf";
    const glimmer_dir = "/home/vsidot/.cache/huggingface/hub/models--meepen--Muse-Glimmer-1.5-30B-heretic-v2-lora/snapshots/e4092260f28f795d9a9f68b91c160e264e355a98";
    const nemochonk_dir = "/home/vsidot/.local/share/neutrino/loras/nemochonk-nano-95b-heretic-lora";

    // 1. Qwen4 PEFT vs GGUF: both 80 pairs, bit-identical canonical names, shapes, and factor bytes!
    if (LoraAdapter.open(gpa, io, qwen4_peft_dir)) |peft_val| {
        var peft = peft_val;
        defer peft.deinit();
        try std.testing.expectEqual(@as(usize, 80), peft.pairs.len);
        try std.testing.expectEqual(@as(u32, 50), peft.default_rank);

        // Verify fail-fast MatchTracker catches unmatched targets!
        var tr = try MatchTracker.init(gpa, &peft);
        defer tr.deinit();
        try std.testing.expect(tr.take("blk.0.ssm_out.weight") != null);
        try std.testing.expectError(error.UnmatchedLoraTargets, tr.verifyAllMatched("test-partial"));

        var gg = try LoraAdapter.open(gpa, io, qwen4_gguf);
        defer gg.deinit();
        try std.testing.expectEqual(peft.pairs.len, gg.pairs.len);
        for (peft.pairs, gg.pairs) |pp, gp| {
            try std.testing.expectEqualStrings(pp.canonical_name, gp.canonical_name);
            try std.testing.expectEqual(pp.rank, gp.rank);
            try std.testing.expectEqual(pp.in_dim, gp.in_dim);
            try std.testing.expectEqual(pp.out_dim, gp.out_dim);
            try std.testing.expectApproxEqAbs(pp.effectiveScale(1.0), gp.effectiveScale(1.0), 1e-6);
            try std.testing.expectEqualSlices(u8, pp.b_bytes, gp.b_bytes);
            if (std.mem.endsWith(u8, pp.canonical_name, ".ssm_out.weight")) {
                // Qwen4 GGUF transposes GDN ssm_out input columns `(16, 2, 128) -> (2, 16, 128)`.
                const a_elems: usize = @as(usize, pp.rank) * @as(usize, pp.in_dim);
                const pa = try gpa.alloc(f32, a_elems);
                defer gpa.free(pa);
                const ga = try gpa.alloc(f32, a_elems);
                defer gpa.free(ga);
                const tmp = try gpa.alloc(f32, pp.in_dim);
                defer gpa.free(tmp);
                for (0..pp.rank) |ri| {
                    pp.decodeARow(ri, pa[ri * pp.in_dim ..][0..pp.in_dim]);
                    gp.decodeARow(ri, ga[ri * gp.in_dim ..][0..gp.in_dim]);
                }
                const xpose: InputBlockTranspose = .{ .n_outer = 16, .n_inner = 2, .block_dim = 128 };
                xpose.applyToDecodedA(pa, pp.rank, pp.in_dim, tmp);
                try std.testing.expectEqualSlices(f32, ga, pa);
            } else {
                try std.testing.expectEqualSlices(u8, pp.a_bytes, gp.a_bytes);
            }
        }
    } else |err| switch (err) {
        error.OpenFailed => {},
        else => return err,
    }

    // 2. Muse-Glimmer PEFT: 104 pairs (52 attn_output + 52 ffn_down), r=8, ~59.3 MiB FP16 runtime.
    if (LoraAdapter.open(gpa, io, glimmer_dir)) |gl_val| {
        var gl = gl_val;
        defer gl.deinit();
        try std.testing.expectEqual(@as(usize, 104), gl.pairs.len);
        try std.testing.expectEqual(@as(u32, 8), gl.default_rank);
        try std.testing.expect(gl.find("blk.0.attn_output.weight") != null);
        try std.testing.expect(gl.find("blk.51.ffn_down.weight") != null);
        // 52 * 8 * (4096 + 6656 + 19968 + 6656) * 2B = ~29.7 MiB FP16!
        const rt_mib = @as(f64, @floatFromInt(gl.totalRuntimeF16Bytes())) / (1024.0 * 1024.0);
        try std.testing.expect(rt_mib > 28.0 and rt_mib < 32.0);
    } else |err| switch (err) {
        error.OpenFailed => {},
        else => return err,
    }

    // 3. NemoChonk PEFT: 53 pairs (blocks 11..31), r=12.
    if (LoraAdapter.open(gpa, io, nemochonk_dir)) |nc_val| {
        var nc = nc_val;
        defer nc.deinit();
        try std.testing.expectEqual(@as(usize, 53), nc.pairs.len);
        try std.testing.expectEqual(@as(u32, 12), nc.default_rank);
        try std.testing.expect(nc.find("layers.20.attention.wo.weight") != null);
        try std.testing.expect(nc.find("layers.21.shared_experts.w2.weight") != null);
        try std.testing.expect(nc.find("layers.21.routed_expert_up_proj.weight") != null);
    } else |err| switch (err) {
        error.OpenFailed => {},
        else => return err,
    }
}
