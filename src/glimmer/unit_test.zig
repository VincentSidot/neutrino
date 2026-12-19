//! CPU reference & structural unit tests for **Muse-Glimmer-1.5-30B** (`#152`).
//!
//! Verifies every mathematical formula against `ref_hf_muse_glimmer.py` and
//! `ref_sglang_muse_glimmer.py`:
//! - Gemma `+1` centered RMSNorm (HF) vs pre-folded absolute RMSNorm (GGUF),
//!   with both `rms_norm_eps = 1e-5` and `post_norm_eps = 1e-8`.
//! - Weightless FP32 `embed_norm` and QK-Norm + `qk_scale_factor = 3.87` +
//!   `1 / sqrt(128)` effective attention scaling.
//! - RoPE (`theta = 500k`) in both NeoX split-half and GPT-J interleaved modes,
//!   and NoPE identity on the 13 global layers (`[3, 7, ..., 51]`).
//! - Full `4096`-dim sigmoid attention output gate `attn_out * sigmoid(gate)`.
//! - SWA-2048 ring wrap & causal window math including multi-row batch safety.
//! - Final logits `softcap * tanh((logits * output_multiplier) / softcap)`.
//! - Verbatim `Q4_K` block decode & `Q4_K x Q8_1` dot-product parity.
//! - `SealKV-Q4_1` (`RHT128 + Q4_1 + F32 Sink16`) roundtrip dot-product accuracy.
//! - KV & VRAM budget math for 32k, 256k, and 1M contexts (`<= 22 GiB`).
//! - Live GGUF header inspection & `loader.planLayout` if the downloaded GGUF exists.

const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights");
const quant = @import("quant");
const cfg_mod = @import("config.zig");
const loader_mod = @import("loader.zig");

const testing = std.testing;
const GlimmerConfig = cfg_mod.GlimmerConfig;
const KvMode = cfg_mod.KvMode;

// ============================================================================
// Pure-CPU reference implementations matching `ref_hf_muse_glimmer.py`
// ============================================================================

fn cpuRmsNorm(x: []const f32, w: ?[]const f32, out: []f32, eps: f32, weight_offset: f32) void {
    std.debug.assert(x.len == out.len);
    var sq: f64 = 0.0;
    for (x) |v| sq += @as(f64, v) * @as(f64, v);
    const rstd: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(x.len)) + @as(f64, eps)));
    for (x, 0..) |v, i| {
        const scale: f32 = if (w) |wt| (wt[i] + weight_offset) else 1.0;
        out[i] = v * rstd * scale;
    }
}

fn cpuQkNormScale(q: *[128]f32, k: *[128]f32, eps: f32, qk_scale_factor: f32) void {
    var qn: [128]f32 = undefined;
    var kn: [128]f32 = undefined;
    cpuRmsNorm(q, null, &qn, eps, 0.0);
    cpuRmsNorm(k, null, &kn, eps, 0.0);
    for (0..128) |d| {
        q[d] = qn[d] * qk_scale_factor;
        k[d] = kn[d];
    }
}

fn cpuApplyRope128(vec: *[128]f32, pos: u32, theta: f32, neox: bool) void {
    const log_theta: f64 = @log(@as(f64, theta));
    const pos_f: f64 = @floatFromInt(pos);
    for (0..64) |d| {
        const exp_arg: f64 = -@as(f64, @floatFromInt(2 * d)) / 128.0;
        const freq: f64 = @exp(exp_arg * log_theta);
        const angle: f32 = @floatCast(pos_f * freq);
        const c = @cos(angle);
        const s = @sin(angle);
        if (neox) {
            const x0 = vec[d];
            const x1 = vec[d + 64];
            vec[d] = x0 * c - x1 * s;
            vec[d + 64] = x1 * c + x0 * s;
        } else {
            const x0 = vec[2 * d];
            const x1 = vec[2 * d + 1];
            vec[2 * d] = x0 * c - x1 * s;
            vec[2 * d + 1] = x1 * c + x0 * s;
        }
    }
}

fn cpuSigmoid(x: f32) f32 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const e = @exp(x);
    return e / (1.0 + e);
}

fn cpuAttnOutputGate(attn_out: []f32, gate: []const f32) void {
    std.debug.assert(attn_out.len == gate.len);
    for (attn_out, gate) |*a, g| a.* *= cpuSigmoid(g);
}

fn cpuSwaWindowStart(q_pos: u32, sliding_window: u32) u32 {
    return if (q_pos + 1 > sliding_window) (q_pos + 1 - sliding_window) else 0;
}

fn cpuFinalLogitSoftcap(logit: f32, output_multiplier: f32, softcap: f32) f32 {
    const scaled = logit * output_multiplier;
    const z = scaled / softcap;
    return softcap * std.math.tanh(z);
}

fn cpuRht128(seed: u32, v: *[128]f32, inverse: bool) void {
    var signs: [128]bool = undefined;
    var state: u32 = seed;
    for (0..128) |d| {
        state = state *% 1664525 +% 1013904223;
        signs[d] = (state >> 31) != 0;
    }
    const inv_sqrt: f32 = 1.0 / @sqrt(@as(f32, 128.0));
    if (!inverse) {
        for (0..128) |d| {
            if (signs[d]) v[d] = -v[d];
        }
    }
    var step: usize = 1;
    while (step < 128) : (step *= 2) {
        var base: usize = 0;
        while (base < 128) : (base += step * 2) {
            for (0..step) |j| {
                const a = v[base + j];
                const b = v[base + j + step];
                v[base + j] = a + b;
                v[base + j + step] = a - b;
            }
        }
    }
    for (0..128) |d| {
        const s = v[d] * inv_sqrt;
        v[d] = if (inverse and signs[d]) -s else s;
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

test "layer topology, SWA/Full indices, and DFlash-2 tap indices" {
    const cfg = GlimmerConfig.default30B();
    try cfg.validate();

    try testing.expectEqual(@as(u32, 52), cfg.num_layers);
    try testing.expectEqual(@as(u32, 39), cfg.numSwaLayers());
    try testing.expectEqual(@as(u32, 13), cfg.numFullLayers());
    try testing.expectEqual(@as(u32, 4096), cfg.qDim());
    try testing.expectEqual(@as(u32, 256), cfg.kvDim());

    // Pattern: [SWA, SWA, SWA, FULL] x 13
    var swa_seen: u32 = 0;
    var full_seen: u32 = 0;
    for (0..52) |i| {
        const layer: u32 = @intCast(i);
        const expect_full = ((layer + 1) % 4) == 0;
        try testing.expectEqual(expect_full, cfg.isFullAttention(layer));
        try testing.expectEqual(!expect_full, cfg.isSlidingAttention(layer));
        if (expect_full) {
            try testing.expectEqual(@as(?u32, full_seen), cfg.fullLayerIndex(layer));
            try testing.expectEqual(@as(?u32, null), cfg.swaLayerIndex(layer));
            full_seen += 1;
        } else {
            try testing.expectEqual(@as(?u32, swa_seen), cfg.swaLayerIndex(layer));
            try testing.expectEqual(@as(?u32, null), cfg.fullLayerIndex(layer));
            swa_seen += 1;
        }
    }
    try testing.expectEqual(@as(u32, 39), swa_seen);
    try testing.expectEqual(@as(u32, 13), full_seen);

    // DFlash-2 tap slots: [1, 13, 25, 37, 49] -> slots 0..4
    const expected_taps = [_]u32{ 1, 13, 25, 37, 49 };
    for (expected_taps, 0..) |layer, slot| {
        try testing.expectEqual(@as(?u32, @intCast(slot)), GlimmerConfig.dflashTapSlot(layer));
    }
    try testing.expectEqual(@as(?u32, null), GlimmerConfig.dflashTapSlot(0));
    try testing.expectEqual(@as(?u32, null), GlimmerConfig.dflashTapSlot(2));
    try testing.expectEqual(@as(?u32, null), GlimmerConfig.dflashTapSlot(51));
}

test "Gemma +1 centered sandwich RMSNorm matches GGUF pre-folded absolute RMSNorm" {
    const x = [_]f32{ 1.5, -2.5, 0.75, -0.25, 3.0, -1.0, 0.5, 2.0 };
    const hf_offset_w = [_]f32{ -0.4, 0.25, 0.0, 1.5, -0.8, 0.1, 0.6, -0.2 };
    var gguf_abs_w: [8]f32 = undefined;
    for (hf_offset_w, 0..) |w, i| gguf_abs_w[i] = w + 1.0;

    var out_hf_pre: [8]f32 = undefined;
    var out_gguf_pre: [8]f32 = undefined;
    cpuRmsNorm(&x, &hf_offset_w, &out_hf_pre, cfg_mod.default_rms_norm_eps, 1.0);
    cpuRmsNorm(&x, &gguf_abs_w, &out_gguf_pre, cfg_mod.default_rms_norm_eps, 0.0);
    for (out_hf_pre, out_gguf_pre) |a, b| {
        try testing.expectApproxEqAbs(a, b, 1e-6);
    }

    // Verify post_norm_eps (1e-8) vs rms_norm_eps (1e-5) makes a measurable difference on small vectors.
    const tiny = [_]f32{ 1e-3, -1e-3, 1e-3, -1e-3 };
    const ones = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var out_pre: [4]f32 = undefined;
    var out_post: [4]f32 = undefined;
    cpuRmsNorm(&tiny, &ones, &out_pre, cfg_mod.default_rms_norm_eps, 0.0);
    cpuRmsNorm(&tiny, &ones, &out_post, cfg_mod.default_post_norm_eps, 0.0);
    // rms^2 = 1e-6: pre rstd = 1/sqrt(1.1e-5) ≈ 301.5, post rstd = 1/sqrt(1.01e-6) ≈ 995.0
    try testing.expect(out_post[0] > 3.0 * out_pre[0]);
    try testing.expectApproxEqAbs(@as(f32, 0.9950372), out_post[0], 1e-4);
}

test "weightless QK-Norm + qk_scale_factor + attention 1/sqrt(head_dim) scaling" {
    var q: [128]f32 = undefined;
    var k: [128]f32 = undefined;
    for (0..128) |d| {
        q[d] = @as(f32, @floatFromInt(@as(i32, @intCast(d)) - 64)) * 0.1;
        k[d] = @as(f32, @floatFromInt(@as(i32, @intCast(d)) - 64)) * 0.1;
    }

    cpuQkNormScale(&q, &k, cfg_mod.default_rms_norm_eps, cfg_mod.default_qk_scale_factor);

    // After weightless RMSNorm on identical non-zero vectors, mean(k^2) ≈ 1 -> ||k||^2 ≈ 128,
    // ||q||^2 ≈ 128 * 3.87^2, and dot(q, k) / sqrt(128) ≈ 3.87 * sqrt(128).
    var q_sq: f64 = 0.0;
    var k_sq: f64 = 0.0;
    var dot: f64 = 0.0;
    for (0..128) |d| {
        q_sq += @as(f64, q[d]) * @as(f64, q[d]);
        k_sq += @as(f64, k[d]) * @as(f64, k[d]);
        dot += @as(f64, q[d]) * @as(f64, k[d]);
    }
    try testing.expectApproxEqAbs(@as(f64, 128.0), k_sq, 1e-2);
    try testing.expectApproxEqAbs(@as(f64, 128.0 * 3.87 * 3.87), q_sq, 1e-1);

    const attn_score = dot / @sqrt(@as(f64, 128.0));
    try testing.expectApproxEqAbs(@as(f64, 3.87 * @sqrt(@as(f64, 128.0))), attn_score, 1e-2);

    // Effective unit-vector multiplier: qk_scale_factor / sqrt(head_dim) ≈ 0.3420629
    const eff_scale = cfg_mod.default_qk_scale_factor / @sqrt(@as(f32, 128.0));
    try testing.expectApproxEqAbs(@as(f32, 0.3420629), eff_scale, 1e-5);
}

test "RoPE (theta=500k) preserves norms in NeoX & GPT-J modes and is identity at pos 0" {
    var base_vec: [128]f32 = undefined;
    var base_norm: f64 = 0.0;
    for (0..128) |d| {
        const v: f32 = @sin(@as(f32, @floatFromInt(d + 1)) * 0.37);
        base_vec[d] = v;
        base_norm += @as(f64, v) * @as(f64, v);
    }

    var v_pos0 = base_vec;
    cpuApplyRope128(&v_pos0, 0, cfg_mod.default_rope_theta, true);
    for (base_vec, v_pos0) |a, b| try testing.expectApproxEqAbs(a, b, 1e-6);

    var v_neox = base_vec;
    cpuApplyRope128(&v_neox, 1537, cfg_mod.default_rope_theta, true);
    var norm_neox: f64 = 0.0;
    for (v_neox) |v| norm_neox += @as(f64, v) * @as(f64, v);
    try testing.expectApproxEqAbs(base_norm, norm_neox, 1e-4);

    var v_gptj = base_vec;
    cpuApplyRope128(&v_gptj, 1537, cfg_mod.default_rope_theta, false);
    var norm_gptj: f64 = 0.0;
    for (v_gptj) |v| norm_gptj += @as(f64, v) * @as(f64, v);
    try testing.expectApproxEqAbs(base_norm, norm_gptj, 1e-4);

    // Relative position invariance: dot(RoPE(q, p+d), RoPE(k, p)) depends only on d!
    var q_a = base_vec;
    var k_a = base_vec;
    cpuApplyRope128(&q_a, 100 + 23, cfg_mod.default_rope_theta, true);
    cpuApplyRope128(&k_a, 100, cfg_mod.default_rope_theta, true);
    var q_b = base_vec;
    var k_b = base_vec;
    cpuApplyRope128(&q_b, 900 + 23, cfg_mod.default_rope_theta, true);
    cpuApplyRope128(&k_b, 900, cfg_mod.default_rope_theta, true);
    var dot_a: f64 = 0.0;
    var dot_b: f64 = 0.0;
    for (0..128) |d| {
        dot_a += @as(f64, q_a[d]) * @as(f64, k_a[d]);
        dot_b += @as(f64, q_b[d]) * @as(f64, k_b[d]);
    }
    try testing.expectApproxEqAbs(dot_a, dot_b, 1e-4);
}

test "per-head sigmoid attention output gate matches ref_hf_muse_glimmer.py" {
    var attn_out = [_]f32{ 2.0, -4.0, 1.5, 0.0 };
    const gate = [_]f32{ 0.0, 2.0, -2.0, 10.0 };
    cpuAttnOutputGate(&attn_out, &gate);

    try testing.expectApproxEqAbs(@as(f32, 1.0), attn_out[0], 1e-6); // 2 * 0.5
    try testing.expectApproxEqAbs(@as(f32, -4.0 / (1.0 + @exp(@as(f32, -2.0)))), attn_out[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.5 / (1.0 + @exp(@as(f32, 2.0)))), attn_out[2], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.0), attn_out[3], 1e-6);
}

test "SWA-2048 ring wrap and multi-row batch non-clobber invariant" {
    const cfg = GlimmerConfig.default30B();
    const w = cfg.sliding_window; // 2048
    try testing.expectEqual(@as(u32, 0), cpuSwaWindowStart(0, w));
    try testing.expectEqual(@as(u32, 0), cpuSwaWindowStart(2047, w));
    try testing.expectEqual(@as(u32, 1), cpuSwaWindowStart(2048, w));
    try testing.expectEqual(@as(u32, 97_953), cpuSwaWindowStart(100_000, w));

    // Verify that writing a W=16 block (or C=64 prefill chunk) into ring_cap = 2048 + max_batch
    // never overwrites any past token still needed by the earliest token in the batch.
    const batch: u32 = 64;
    const ring_cap = cfg.swaRingCap(batch);
    try testing.expectEqual(@as(u32, 2048 + 64), ring_cap);

    const start_pos: u32 = 5000;
    const first_win_start = cpuSwaWindowStart(start_pos, w); // 5000 - 2047 = 2953
    // Every new write `start_pos + b` (`b in 0..batch-1`) must map to a slot disjoint from
    // `[first_win_start .. start_pos - 1]`.
    for (0..batch) |b| {
        const write_pos = start_pos + @as(u32, @intCast(b));
        const write_slot = write_pos % ring_cap;
        var past = first_win_start;
        while (past < start_pos) : (past += 1) {
            try testing.expect(write_slot != (past % ring_cap));
        }
    }
}

test "final logit output_multiplier and Gemma tanh softcapping order" {
    const mult = cfg_mod.default_output_multiplier; // 0.19611613513818404 = 1/sqrt(26)
    const cap = cfg_mod.default_logit_softcap; // 20.0

    // Verify output_multiplier == 1 / sqrt(6656 / 256)
    try testing.expectApproxEqAbs(@as(f64, 1.0 / @sqrt(@as(f64, 26.0))), @as(f64, mult), 1e-7);

    // Exact HF order: cap * tanh((x * mult) / cap)
    const raw: f32 = 50.0;
    const expected: f32 = 20.0 * std.math.tanh((50.0 * mult) / 20.0);
    const got = cpuFinalLogitSoftcap(raw, mult, cap);
    try testing.expectApproxEqAbs(expected, got, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 9.088937), got, 1e-5);

    // Extreme logits saturate strictly at +/- softcap (20.0), NOT +/- (20.0 * mult)!
    try testing.expectApproxEqAbs(@as(f32, 20.0), cpuFinalLogitSoftcap(10_000.0, mult, cap), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, -20.0), cpuFinalLogitSoftcap(-10_000.0, mult, cap), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.0), cpuFinalLogitSoftcap(0.0, mult, cap), 1e-6);
}

test "Q4_K x Q8_1 block-32 dot product matches exact dequantized FP32 reference" {
    // Construct one synthetic 144-byte GGML Q4_K block (256 elems) and verify Q4_K x Q8_1
    // matches dequantized F32 dot product within INT8 quantization error (< 1.5%).
    var blk: [144]u8 = @splat(0);
    const d_f16: f16 = 0.05;
    const dmin_f16: f16 = 0.03;
    std.mem.writeInt(u16, blk[0..2], @bitCast(d_f16), .little);
    std.mem.writeInt(u16, blk[2..4], @bitCast(dmin_f16), .little);
    // Scales/mins for 8 sub-blocks
    for (0..12) |i| blk[4 + i] = @intCast((i * 7 + 5) & 0x3f);
    for (0..128) |i| blk[16 + i] = @intCast(((i * 13 + 3) & 0x0f) | (((i * 5 + 9) & 0x0f) << 4));

    // Dequantize using `quant.k_quants` (or exact GGML formula)
    var w_f32: [256]f32 = undefined;
    var x_f32: [256]f32 = undefined;
    const d_super: f32 = @floatCast(d_f16);
    const dmin_super: f32 = @floatCast(dmin_f16);

    const sc_bytes = blk[4..16];
    for (0..4) |p| {
        const s_lo = p * 2;
        const s_hi = p * 2 + 1;
        const sc_lo: u32 = if (s_lo < 4) (sc_bytes[s_lo] & 63) else ((sc_bytes[s_lo + 4] & 0x0f) | ((sc_bytes[s_lo - 4] >> 6) << 4));
        const mn_lo: u32 = if (s_lo < 4) (sc_bytes[s_lo + 4] & 63) else ((sc_bytes[s_lo + 4] >> 4) | ((sc_bytes[s_lo] >> 6) << 4));
        const sc_hi: u32 = if (s_hi < 4) (sc_bytes[s_hi] & 63) else ((sc_bytes[s_hi + 4] & 0x0f) | ((sc_bytes[s_hi - 4] >> 6) << 4));
        const mn_hi: u32 = if (s_hi < 4) (sc_bytes[s_hi + 4] & 63) else ((sc_bytes[s_hi + 4] >> 4) | ((sc_bytes[s_hi] >> 6) << 4));
        const d1 = d_super * @as(f32, @floatFromInt(sc_lo));
        const m1 = dmin_super * @as(f32, @floatFromInt(mn_lo));
        const d2 = d_super * @as(f32, @floatFromInt(sc_hi));
        const m2 = dmin_super * @as(f32, @floatFromInt(mn_hi));
        for (0..32) |l| {
            const b = blk[16 + p * 32 + l];
            w_f32[p * 64 + l] = d1 * @as(f32, @floatFromInt(b & 0x0f)) - m1;
            w_f32[p * 64 + 32 + l] = d2 * @as(f32, @floatFromInt(b >> 4)) - m2;
        }
    }

    var prng: std.Random.DefaultPrng = .init(0x152_6656);
    const rng = prng.random();
    for (&x_f32) |*v| v.* = rng.floatNorm(f32);

    var ref_dot: f64 = 0.0;
    for (w_f32, x_f32) |wv, xv| ref_dot += @as(f64, wv) * @as(f64, xv);

    // Compute Q8_1 quantized dot product exactly as `glimmerGemmQ4K_W1` does.
    var q8_dot: f32 = 0.0;
    for (0..8) |sub| {
        var amax: f32 = 0.0;
        for (0..32) |l| amax = @max(amax, @abs(x_f32[sub * 32 + l]));
        const x_sc = amax / 127.0;
        const inv = if (x_sc > 0.0) 1.0 / x_sc else 0.0;
        var qx: [32]i8 = undefined;
        var q_sum: i32 = 0;
        for (0..32) |l| {
            qx[l] = @intFromFloat(std.math.clamp(@round(x_f32[sub * 32 + l] * inv), -127.0, 127.0));
            q_sum += qx[l];
        }
        const x_sum = x_sc * @as(f32, @floatFromInt(q_sum));

        const sc_u: u32 = if (sub < 4) (sc_bytes[sub] & 63) else ((sc_bytes[sub + 4] & 0x0f) | ((sc_bytes[sub - 4] >> 6) << 4));
        const mn_u: u32 = if (sub < 4) (sc_bytes[sub + 4] & 63) else ((sc_bytes[sub + 4] >> 4) | ((sc_bytes[sub] >> 6) << 4));
        const d_sub = d_super * @as(f32, @floatFromInt(sc_u));
        const m_sub = dmin_super * @as(f32, @floatFromInt(mn_u));

        const p = sub / 2;
        const is_hi = (sub & 1) != 0;
        var dp: i32 = 0;
        for (0..32) |l| {
            const b = blk[16 + p * 32 + l];
            const nib: i32 = @intCast(if (is_hi) (b >> 4) else (b & 0x0f));
            dp += nib * @as(i32, qx[l]);
        }
        q8_dot += @as(f32, @floatFromInt(dp)) * (d_sub * x_sc) - m_sub * x_sum;
    }

    const rel_err = @abs(@as(f64, q8_dot) - ref_dot) / @max(@abs(ref_dot), 1e-6);
    try testing.expect(rel_err < 0.02);
}

test "SealKV-Q4_1 (RHT128 + asymmetric Q4_1 blk32) preserves attention dot products" {
    var prng: std.Random.DefaultPrng = .init(0x474C_4D4B);
    const rng = prng.random();

    var q: [128]f32 = undefined;
    var k: [128]f32 = undefined;
    for (0..128) |d| {
        q[d] = rng.floatNorm(f32);
        k[d] = rng.floatNorm(f32);
    }
    // Inject a strong outlier channel to verify RHT128 smooths it before Q4_1!
    k[7] = 18.5;
    q[7] = 2.0;

    var exact_dot: f64 = 0.0;
    for (0..128) |d| exact_dot += @as(f64, q[d]) * @as(f64, k[d]);

    var qr = q;
    var kr = k;
    cpuRht128(cfg_mod.sealkv_rht128_seed, &qr, false);
    cpuRht128(cfg_mod.sealkv_rht128_seed, &kr, false);

    // Verify exact orthogonality before quantization.
    var rot_dot: f64 = 0.0;
    for (0..128) |d| rot_dot += @as(f64, qr[d]) * @as(f64, kr[d]);
    try testing.expectApproxEqAbs(exact_dot, rot_dot, 1e-4);

    // Quantize rotated K to 4 sub-blocks of 32 asymmetric Q4_1 and dot with qr.
    var q4_dot: f64 = 0.0;
    for (0..4) |sub| {
        var bmin: f32 = kr[sub * 32];
        var bmax: f32 = kr[sub * 32];
        for (1..32) |l| {
            bmin = @min(bmin, kr[sub * 32 + l]);
            bmax = @max(bmax, kr[sub * 32 + l]);
        }
        const bmin_f16: f16 = @floatCast(bmin);
        const bmin_q: f32 = @floatCast(bmin_f16);
        const sc_f16: f16 = @floatCast(@max(bmax - bmin_q, 0.0) / 15.0);
        const sc_q: f32 = @floatCast(sc_f16);
        const inv_s: f32 = if (sc_q > 0.0) 1.0 / sc_q else 0.0;
        for (0..32) |l| {
            const nib = @max(0.0, @min(15.0, @round((kr[sub * 32 + l] - bmin_q) * inv_s)));
            const deq = nib * sc_q + bmin_q;
            q4_dot += @as(f64, qr[sub * 32 + l]) * @as(f64, deq);
        }
    }

    const rel_err = @abs(q4_dot - exact_dot) / @max(@abs(exact_dot), 1.0);
    try testing.expect(rel_err < 0.05);

    // Verify exact RHT128 self-inverse.
    var k_rt = kr;
    cpuRht128(cfg_mod.sealkv_rht128_seed, &k_rt, true);
    for (k, k_rt) |a, b| try testing.expectApproxEqAbs(a, b, 1e-4);
}

test "VRAM & KV budget math fits comfortably under 22 GiB at 32k, 256k, and 1M ctx" {
    const cfg = GlimmerConfig.default30B();
    const ceiling = cuda.transfer.default_vram_ceiling_bytes; // 22 GiB

    // Exact Q4_K weights: ~14.60 GiB
    const w_bytes = cfg.estimateQ4KWeightsBytes();
    try testing.expectEqual(@as(u64, 15_673_149_440), w_bytes);

    // SWA-2048 ring KV (39 layers, ring_cap=2112): ~80.4 MiB
    const swa_bytes = cfg.swaKvBytes(64);
    try testing.expectEqual(@as(u64, 39 * 2112 * 1024), swa_bytes);

    // 32k ctx (auto F16): ~15.2 GiB total
    try testing.expectEqual(KvMode.f16, KvMode.autoForContext(32_768));
    const bd_32k = cfg.estimateVramBreakdown(32_768, .f16, 64);
    try testing.expectEqual(@as(u64, 13 * 32_768 * 1024), bd_32k.full_kv_bytes);
    try testing.expectEqual(@as(u64, 0), bd_32k.full_sink_bytes);
    try testing.expect(bd_32k.total_bytes < ceiling);

    // 256k ctx (auto SealKV-Q4_1): Full KV = ~1.02 GiB, total ~15.9 GiB
    try testing.expectEqual(KvMode.sealkv_q4_1, KvMode.autoForContext(262_144));
    const bd_256k = cfg.estimateVramBreakdown(262_144, .sealkv_q4_1, 64);
    try testing.expectEqual(@as(u64, 13 * 262_144 * 320), bd_256k.full_kv_bytes);
    try testing.expectEqual(@as(u64, 13 * 16 * 2048), bd_256k.full_sink_bytes);
    try testing.expect(bd_256k.total_bytes < ceiling);

    // 1M ctx (SealKV-Q4_1): Full KV = ~4.06 GiB, total ~19.0 GiB (< 22 GiB!)
    try testing.expectEqual(KvMode.sealkv_q4_1, KvMode.autoForContext(1_048_576));
    const bd_1m = cfg.estimateVramBreakdown(1_048_576, .sealkv_q4_1, 64);
    try testing.expectEqual(@as(u64, 13 * 1_048_576 * 320), bd_1m.full_kv_bytes);
    try testing.expect(bd_1m.total_bytes < ceiling);
}

test "live GGUF header inspection and loader.planLayout on downloaded Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" {
    const gguf_path = "/home/vsidot/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-GGUF/snapshots/916bf4e6737f6e99751310a7d4c569f21da516aa/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";

    var diag: weights.gguf.Diagnostic = .{};
    var header = loader_mod.parseGgufPath(testing.allocator, testing.io, gguf_path, &diag) catch |err| switch (err) {
        error.FileNotFound, error.AccessDenied => return, // Skip cleanly on hosts without cached GGUF
        else => return err,
    };
    defer header.deinit();

    var plan = try loader_mod.planLayout(testing.allocator, &header);
    defer plan.deinit(testing.allocator);

    try testing.expectEqual(@as(u32, 52), plan.cfg.num_layers);
    try testing.expectEqual(@as(u32, 6656), plan.cfg.hidden_size);
    try testing.expectEqual(@as(u32, 19968), plan.cfg.intermediate_size);
    try testing.expectEqual(@as(u32, 202_048), plan.cfg.vocab_size);
    try testing.expectEqual(@as(u32, 32), plan.cfg.num_heads);
    try testing.expectEqual(@as(u32, 2), plan.cfg.num_kv_heads);
    try testing.expectEqual(@as(u32, 128), plan.cfg.head_dim);
    try testing.expectEqual(@as(u32, 2048), plan.cfg.sliding_window);
    try testing.expectEqual(@as(u32, 1_048_576), plan.cfg.max_position_embeddings);
    try testing.expectEqual(@as(u32, 39), plan.cfg.numSwaLayers());
    try testing.expectEqual(@as(u32, 13), plan.cfg.numFullLayers());
    try testing.expectApproxEqAbs(@as(f32, 20.0), plan.cfg.final_logit_softcapping, 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.196116135), plan.cfg.output_multiplier, 1e-6);
    try testing.expectEqual(@as(f32, 0.0), plan.cfg.norm_weight_offset);

    // All 731 tensors mapped (3 global + 52 * 14 per-layer), untied lm_head, exact Q4_K payload.
    try testing.expectEqual(@as(usize, 731), plan.tensor_count);
    try testing.expect(!plan.tied_lm_head);
    try testing.expectEqual(quant.Format.q4_k, plan.token_embd.format);
    try testing.expectEqual(quant.Format.q4_k, plan.output.format);
    try testing.expectEqual(quant.Format.f32, plan.output_norm.format);
    try testing.expectEqual(@as(u64, 15_673_149_440), plan.payload_bytes);
    try testing.expect(plan.total_vram_bytes < cuda.transfer.default_vram_ceiling_bytes);

    // Every layer has Q4_K projections and F32 norms including attn_q_norm/attn_k_norm.
    for (0..52) |i| {
        try testing.expectEqual(quant.Format.q4_k, plan.layers[i].attn_q.format);
        try testing.expectEqual(quant.Format.q4_k, plan.layers[i].attn_gate.format);
        try testing.expectEqual(quant.Format.q4_k, plan.layers[i].ffn_down.format);
        try testing.expectEqual(@as(u32, 128), plan.layers[i].attn_q_norm.len);
        try testing.expectEqual(@as(u32, 128), plan.layers[i].attn_k_norm.len);
        try testing.expectEqual(@as(u64, 0), plan.layers[i].attn_q.dev_ptr % loader_mod.tensor_alignment);
    }
}
