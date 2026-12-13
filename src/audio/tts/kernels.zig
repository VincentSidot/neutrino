//! Pure-Zig NVPTX (`sm_86`) GPU kernels for **VoXtream3 + Mimi Codec** (`#74`).
//!
//! Strictly compiled only when `-Denable-tts=true` (e.g. `profiles/voice-1m.zon`)
//! so text-only `neutrino-serve` builds compile zero TTS PTX/CUBINs.
//!
//! Exported kernels:
//! - `ttsPrepConvIn`: Concatenates streaming left-history `[C, TP]` with `[C, T]` and saves new tail.
//! - `ttsCausalConv1d`: Valid Conv1D (`[C_in, TP + T] -> [C_out, T]`) + bias (Mimi SEANet).
//! - `ttsStreamingConvTranspose1d`: Streaming overlap-add ConvTranspose1D (grouped/dense, Mimi upsample + SEANet).
//! - `ttsElu`: Elementwise ELU (`x >= 0 ? x : exp(x) - 1`).
//! - `ttsGeluErf`: Exact erf GELU (`mimi_decoder_transformer` FFN).
//! - `ttsAddScale`: Residual add with optional per-channel layer scale (`dst += src * scale`).
//! - `ttsLayerNorm`: Standard LayerNorm with weight + bias (`mimi_decoder_transformer`).
//! - `ttsRmsNorm`: RMSNorm with optional Gemma2 `(1 + w)` unit-offset mode.
//! - `ttsRopeInterleaved`: Batched interleaved 1D RoPE (`(2d, 2d+1)`) with optional Llama-3 `rope_freqs`.
//! - `ttsGqaBatched`: Batched causal/look-ahead/sliding-window GQA with optional prompt attention bias.
//! - `ttsCopyToKv`: Copies projected K/V `[B, S, kv_dim]` into KV cache at `pos_offset`.
//! - `ttsSplitQkv`: Splits Mimi interleaved `[S, 3*D]` QKV projection into `Q`, `K_cache`, `V_cache`.
//! - `ttsMatmulQ80`: Raw GGML `Q8_0` linear projection (`Y = X @ W_q8_0^T + bias`).
//! - `ttsMatmulBf16`: Raw `BF16` linear projection (`Y = X @ W_bf16^T + bias`, optional transposed W).
//! - `ttsMatmulF32`: Dense `F32` linear projection (`Y = X @ W_f32^T + bias`).
//! - `ttsMatmulSplitQ8`: VoXtream3 MoG Q8 table projection (`i8` values + separate `f16` scales).
//! - `ttsGatedAct`: SwiGLU (`mode=0`) or Gemma2 GeGLU tanh (`mode=1`).

const builtin = @import("builtin");

comptime {
    if (builtin.cpu.arch != .nvptx64) {
        @compileError("src/audio/tts/kernels.zig is compiled for nvptx64 only");
    }
}

inline fn barSync() void {
    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
}

inline fn warpSum(val: f32) f32 {
    var acc = val;
    comptime var step: u32 = 1;
    inline while (step < 32) : (step *= 2) {
        const bits: u32 = @bitCast(acc);
        const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
            : [out] "=r" (-> u32),
            : [in] "r" (bits),
              [mask] "r" (step),
        );
        acc += @as(f32, @bitCast(other));
    }
    return acc;
}

inline fn fastExp2(x: f32) f32 {
    return asm volatile ("ex2.approx.ftz.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

inline fn fastLog2(x: f32) f32 {
    return asm volatile ("lg2.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

inline fn fastExp(x: f32) f32 {
    const log2e: f32 = 1.4426950408889634;
    return fastExp2(x * log2e);
}

inline fn fastRsqrt(x: f32) f32 {
    return asm volatile ("rsqrt.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

inline fn fastSin(x: f32) f32 {
    return asm volatile ("sin.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

inline fn fastCos(x: f32) f32 {
    return asm volatile ("cos.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

inline fn readU16Le(ptr: [*]const u8, off: usize) u16 {
    return @as(u16, ptr[off]) | (@as(u16, ptr[off + 1]) << 8);
}

inline fn f16ToF32(bits: u16) f32 {
    return @as(f32, @as(f16, @bitCast(bits)));
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn silu(x: f32) f32 {
    if (x >= 0.0) return x / (1.0 + fastExp(-x));
    const e = fastExp(x);
    return x * (e / (1.0 + e));
}

inline fn geluTanh(x: f32) f32 {
    const c: f32 = 0.7978845608028654;
    const inner = c * (x + 0.044715 * x * x * x);
    const az = @abs(inner);
    const e = if (az > 10.0) @as(f32, 0.0) else fastExp(-2.0 * az);
    const t = (1.0 - e) / (1.0 + e);
    const th = if (inner < 0.0) -t else t;
    return 0.5 * x * (1.0 + th);
}

// Abramowitz & Stegun 7.1.26 rational approximation to erf(x), max error < 1.5e-7.
inline fn approxErf(x: f32) f32 {
    const sign: f32 = if (x < 0.0) -1.0 else 1.0;
    const ax = @abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    const e = if (ax > 6.0) @as(f32, 0.0) else fastExp(-ax * ax);
    return sign * (1.0 - poly * e);
}

inline fn geluErf(x: f32) f32 {
    return 0.5 * x * (1.0 + approxErf(x * 0.7071067811865475));
}

// ============================================================================
// 1. Streaming Causal Conv1D Prep + Valid Conv1D (Mimi SEANet)
// ============================================================================

/// Builds `cat[c, 0..tp+t] = [state[c, 0..tp], inp[c, 0..t]]` and writes the
/// trailing `tp` samples of `cat` into `next_state[c, 0..tp]`.
/// Grid: ((c_dim * (tp + t) + 255) / 256, 1, 1), Block: (256, 1, 1).
export fn ttsPrepConvIn(
    state: [*]const f32,
    inp: [*]const f32,
    cat: [*]f32,
    next_state: [*]f32,
    c_dim: u32,
    tp: u32,
    t_len: u32,
) callconv(.kernel) void {
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    const t_full: u32 = tp + t_len;
    const total: u32 = c_dim * t_full;
    if (gid >= total) return;

    const pos: u32 = gid % t_full;
    const c: u32 = gid / t_full;
    const val: f32 = if (pos < tp)
        state[@as(usize, c) * @as(usize, tp) + pos]
    else
        inp[@as(usize, c) * @as(usize, t_len) + (pos - tp)];

    cat[gid] = val;
    if (pos >= t_len) {
        next_state[@as(usize, c) * @as(usize, tp) + (pos - t_len)] = val;
    }
}

/// Valid causal Conv1D (`inp: [C_in, T_in]`, `w: [C_out, C_in/groups, K]`, `out: [C_out, T_out]`).
/// Grid: ((C_out * T_out + 255) / 256, 1, 1), Block: (256, 1, 1).
export fn ttsCausalConv1d(
    inp: [*]const f32,
    w: [*]const f32,
    bias: [*]const f32,
    out: [*]f32,
    c_in: u32,
    t_in: u32,
    c_out: u32,
    t_out: u32,
    k_size: u32,
    stride: u32,
    dilation: u32,
    groups: u32,
    has_bias: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    const total: u32 = c_out * t_out;
    if (gid >= total) return;

    const oc: u32 = gid % c_out;
    const ot: u32 = gid / c_out;
    const c_in_g: u32 = c_in / groups;
    const c_out_g: u32 = c_out / groups;
    const g: u32 = oc / c_out_g;
    const ic_base: u32 = g * c_in_g;

    var acc: f32 = if (has_bias != 0) bias[oc] else 0.0;
    const w_oc_base: usize = @as(usize, oc) * @as(usize, c_in_g) * @as(usize, k_size);
    const t_origin: u32 = ot * stride;

    var ic_rel: u32 = 0;
    while (ic_rel < c_in_g) : (ic_rel += 1) {
        const ic: u32 = ic_base + ic_rel;
        const in_base: usize = @as(usize, ic) * @as(usize, t_in);
        const w_base: usize = w_oc_base + @as(usize, ic_rel) * @as(usize, k_size);
        var k: u32 = 0;
        while (k < k_size) : (k += 1) {
            const it: u32 = t_origin + k * dilation;
            if (it < t_in) {
                acc = @mulAdd(f32, inp[in_base + it], w[w_base + k], acc);
            }
        }
    }
    out[@as(usize, oc) * @as(usize, t_out) + ot] = acc;
}

// ============================================================================
// 2. Streaming Overlap-Add ConvTranspose1D (Mimi upsample + SEANet)
// ============================================================================
//
// Matches Moshi `StreamingConvTranspose1d` bit-for-bit:
//   - Full output length = `T_out + PT`, where `T_out = T_in * stride`, `PT = k_size - stride`.
//   - For `ft < PT`: adds `partial_in[oc, ft]`.
//   - For `ft < T_out`: stores `y` into `out[oc, ft]`.
//   - For `ft >= T_out`: stores `y - bias[oc]` into `partial_out[oc, ft - T_out]`.
// Weight layout (PyTorch ConvTranspose1d): `[C_in, C_out/groups, K]`.
// Grid: ((C_out * (T_out + PT) + 255) / 256, 1, 1), Block: (256, 1, 1).

export fn ttsStreamingConvTranspose1d(
    inp: [*]const f32,
    w: [*]const f32,
    bias: [*]const f32,
    partial_in: [*]const f32,
    out: [*]f32,
    partial_out: [*]f32,
    c_in: u32,
    t_in: u32,
    c_out: u32,
    k_size: u32,
    stride: u32,
    groups: u32,
    has_bias: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const t_out: u32 = t_in * stride;
    const pt: u32 = k_size - stride;
    const t_full: u32 = t_out + pt;
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (gid >= c_out * t_full) return;

    const oc: u32 = gid % c_out;
    const ft: u32 = gid / c_out;
    const c_in_g: u32 = c_in / groups;
    const c_out_g: u32 = c_out / groups;
    const g: u32 = oc / c_out_g;
    const oc_rel: u32 = oc - g * c_out_g;
    const ic_base: u32 = g * c_in_g;

    var acc: f32 = 0.0;
    const k_start: u32 = ft % stride;

    var ic_rel: u32 = 0;
    while (ic_rel < c_in_g) : (ic_rel += 1) {
        const ic: u32 = ic_base + ic_rel;
        const in_base: usize = @as(usize, ic) * @as(usize, t_in);
        const w_base: usize = (@as(usize, ic) * @as(usize, c_out_g) + oc_rel) * @as(usize, k_size);
        var k: u32 = k_start;
        while (k < k_size) : (k += stride) {
            if (ft < k) break;
            const it: u32 = (ft - k) / stride;
            if (it < t_in) {
                acc = @mulAdd(f32, inp[in_base + it], w[w_base + k], acc);
            }
        }
    }

    if (ft < pt) {
        acc += partial_in[@as(usize, oc) * @as(usize, pt) + ft];
    }
    if (ft < t_out) {
        const b: f32 = if (has_bias != 0) bias[oc] else 0.0;
        out[@as(usize, oc) * @as(usize, t_out) + ft] = acc + b;
    } else {
        // Note: bias is intentionally omitted for `partial_out` so it is added only once
        // when this tail overlaps the next chunk's `ft < t_out` output.
        partial_out[@as(usize, oc) * @as(usize, pt) + (ft - t_out)] = acc;
    }
}

// ============================================================================
// 3. Activations & Residual Adds
// ============================================================================

export fn ttsElu(buf: [*]f32, n_elems: u32) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (gid >= n_elems) return;
    const v = buf[gid];
    if (v < 0.0) buf[gid] = fastExp(v) - 1.0;
}

export fn ttsGeluErf(buf: [*]f32, n_elems: u32) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (gid >= n_elems) return;
    buf[gid] = geluErf(buf[gid]);
}

/// Residual add: `dst[i] += (has_scale != 0) ? src[i] * scale[i % stride] : src[i]`.
export fn ttsAddScale(
    dst: [*]f32,
    src: [*]const f32,
    scale: [*]const f32,
    n_elems: u32,
    stride: u32,
    has_scale: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (gid >= n_elems) return;
    const s: f32 = if (has_scale != 0) scale[gid % stride] else 1.0;
    dst[gid] = @mulAdd(f32, src[gid], s, dst[gid]);
}

// ============================================================================
// 4. LayerNorm & RMSNorm
// ============================================================================

var norm_smem: [16]f32 addrspace(.shared) = undefined;

export fn ttsLayerNorm(
    inp: [*]const f32,
    weight: [*]const f32,
    bias: [*]const f32,
    out: [*]f32,
    d_model: u32,
    eps: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    const base: usize = @as(usize, row) * @as(usize, d_model);

    var s: f32 = 0.0;
    var s2: f32 = 0.0;
    var i: u32 = tid;
    while (i < d_model) : (i += 256) {
        const v = inp[base + i];
        s += v;
        s2 = @mulAdd(f32, v, v, s2);
    }
    const ws = warpSum(s);
    const ws2 = warpSum(s2);
    if (lane == 0) {
        norm_smem[warp] = ws;
        norm_smem[8 + warp] = ws2;
    }
    barSync();

    if (warp == 0) {
        const ts = warpSum(if (lane < 8) norm_smem[lane] else 0.0);
        const ts2 = warpSum(if (lane < 8) norm_smem[8 + lane] else 0.0);
        if (lane == 0) {
            const inv_d = 1.0 / @as(f32, @floatFromInt(d_model));
            const mean = ts * inv_d;
            const variance = @max(ts2 * inv_d - mean * mean, 0.0);
            norm_smem[0] = mean;
            norm_smem[1] = fastRsqrt(variance + eps);
        }
    }
    barSync();

    const mean = norm_smem[0];
    const inv_std = norm_smem[1];
    var j: u32 = tid;
    while (j < d_model) : (j += 256) {
        out[base + j] = @mulAdd(f32, (inp[base + j] - mean) * inv_std, weight[j], bias[j]);
    }
}

export fn ttsRmsNorm(
    inp: [*]const f32,
    weight: [*]const f32,
    out: [*]f32,
    d_model: u32,
    eps: f32,
    unit_offset: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const row: u32 = @workGroupId(0);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    const base: usize = @as(usize, row) * @as(usize, d_model);

    var sum_sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < d_model) : (i += 256) {
        const v = inp[base + i];
        sum_sq = @mulAdd(f32, v, v, sum_sq);
    }
    const ws = warpSum(sum_sq);
    if (lane == 0) norm_smem[warp] = ws;
    barSync();

    if (warp == 0) {
        const total = warpSum(if (lane < 8) norm_smem[lane] else 0.0);
        if (lane == 0) norm_smem[0] = fastRsqrt(total / @as(f32, @floatFromInt(d_model)) + eps);
    }
    barSync();

    const inv_rms = norm_smem[0];
    const add_one: f32 = if (unit_offset != 0) 1.0 else 0.0;
    var j: u32 = tid;
    while (j < d_model) : (j += 256) {
        out[base + j] = inp[base + j] * inv_rms * (weight[j] + add_one);
    }
}

// ============================================================================
// 5. Batched Interleaved 1D RoPE + KV Cache Helpers
// ============================================================================
//
// Interleaved pairs `(x[2d], x[2d+1])` matching both torchtune Llama3.2
// (`phone_former`, `temp_former`, `dep_former`) and Moshi Mimi (`decoder_transformer`).
// Layout of `buf`: `[batch, seq_len, n_heads, head_dim]`.
// Grid: (n_heads, batch * seq_len, 1), Block: (64, 1, 1) — supports head_dim <= 128.

export fn ttsRopeInterleaved(
    buf: [*]f32,
    rope_freqs: [*]const f32,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    pos_start: u32,
    rope_theta: f32,
    use_freqs_table: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h: u32 = @workGroupId(0);
    const row: u32 = @workGroupId(1);
    const d: u32 = @workItemId(0);
    const half: u32 = head_dim >> 1;
    if (d >= half) return;

    const s: u32 = row % seq_len;
    const pos: u32 = pos_start + s;
    const base: usize = (@as(usize, row) * @as(usize, n_heads) + h) * @as(usize, head_dim);

    const inv_dim: f32 = -2.0 / @as(f32, @floatFromInt(head_dim));
    const base_freq = fastExp2(@as(f32, @floatFromInt(d)) * inv_dim * fastLog2(rope_theta));
    const freq = if (use_freqs_table != 0) base_freq / rope_freqs[d] else base_freq;
    const angle = @as(f32, @floatFromInt(pos)) * freq;
    const c = fastCos(angle);
    const s_val = fastSin(angle);

    const idx0 = base + @as(usize, d) * 2;
    const x0 = buf[idx0];
    const x1 = buf[idx0 + 1];
    buf[idx0] = x0 * c - x1 * s_val;
    buf[idx0 + 1] = x0 * s_val + x1 * c;
}

/// Copies projected `src` `[B, S, kv_dim]` into `cache` `[B, max_seq, kv_dim]` at `pos_start`.
/// Grid: ((B * S * kv_dim + 255) / 256, 1, 1), Block: (256, 1, 1).
export fn ttsCopyToKv(
    src: [*]const f32,
    cache: [*]f32,
    batch_size: u32,
    seq_len: u32,
    kv_dim: u32,
    max_seq: u32,
    pos_start: u32,
) callconv(.kernel) void {
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    const total: u32 = batch_size * seq_len * kv_dim;
    if (gid >= total) return;

    const d: u32 = gid % kv_dim;
    const row: u32 = gid / kv_dim;
    const b: u32 = row / seq_len;
    const s: u32 = row % seq_len;
    const dst_row: usize = @as(usize, b) * @as(usize, max_seq) + @as(usize, pos_start + s);
    cache[dst_row * @as(usize, kv_dim) + d] = src[gid];
}

/// Splits Mimi `[S, 3*D]` fused QKV buffer into `q_out[S, D]` and `k_cache/v_cache[pos_start..pos_start+S, D]`.
/// Grid: ((S * D + 255) / 256, 1, 1), Block: (256, 1, 1).
export fn ttsSplitQkv(
    qkv: [*]const f32,
    q_out: [*]f32,
    k_cache: [*]f32,
    v_cache: [*]f32,
    seq_len: u32,
    d_model: u32,
    pos_start: u32,
) callconv(.kernel) void {
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    const total: u32 = seq_len * d_model;
    if (gid >= total) return;

    const d: u32 = gid % d_model;
    const s: u32 = gid / d_model;
    const src_base: usize = @as(usize, s) * @as(usize, d_model) * 3;
    const cache_idx: usize = @as(usize, pos_start + s) * @as(usize, d_model) + d;
    q_out[gid] = qkv[src_base + d];
    k_cache[cache_idx] = qkv[src_base + d_model + d];
    v_cache[cache_idx] = qkv[src_base + d_model * 2 + d];
}

// ============================================================================
// 6. Batched Causal / Look-Ahead / Sliding-Window GQA with Prompt Bias
// ============================================================================
//
// `q`:       `[batch, q_len, n_heads, head_dim]`
// `k_cache`: `[batch, max_seq, n_kv_heads, head_dim]`
// `v_cache`: `[batch, max_seq, n_kv_heads, head_dim]`
// `out`:     `[batch, q_len, n_heads, head_dim]`
// Grid: (n_heads, batch * q_len, 1), Block: (128, 1, 1) — 4 warps per (batch, q_pos, head).

var gqa_m: [4]f32 addrspace(.shared) = undefined;
var gqa_l: [4]f32 addrspace(.shared) = undefined;
var gqa_o: [4 * 128]f32 addrspace(.shared) = undefined;

export fn ttsGqaBatched(
    q: [*]const f32,
    k_cache: [*]const f32,
    v_cache: [*]const f32,
    out: [*]f32,
    q_len: u32,
    kv_len: u32,
    max_seq: u32,
    q_pos_offset: u32,
    look_ahead: u32,
    window: u32,
    prompt_len: u32,
    prompt_bias: f32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h: u32 = @workGroupId(0);
    const row: u32 = @workGroupId(1);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    if (h >= n_heads) return;

    const b: u32 = row / q_len;
    const s: u32 = row % q_len;
    const q_pos: u32 = q_pos_offset + s;

    const kv_h: u32 = h / (n_heads / n_kv_heads);
    const q_base: usize = (@as(usize, row) * @as(usize, n_heads) + h) * @as(usize, head_dim);
    const kv_stride: usize = @as(usize, n_kv_heads) * @as(usize, head_dim);
    const batch_kv_base: usize = @as(usize, b) * @as(usize, max_seq) * kv_stride + @as(usize, kv_h) * @as(usize, head_dim);

    var q_reg: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    var acc: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    inline for (0..4) |r| {
        const d: u32 = lane + @as(u32, @intCast(r)) * 32;
        if (d < head_dim) q_reg[r] = q[q_base + d];
    }

    const end_exclusive: u32 = @min(kv_len, q_pos + look_ahead + 1);
    const win_start: u32 = if (window > 0 and q_pos + 1 > window) (q_pos + 1 - window) else 0;

    var m_max: f32 = -1.0e30;
    var l_sum: f32 = 0.0;

    var kj: u32 = warp;
    while (kj < end_exclusive) : (kj += 4) {
        // Keep prompt sink keys (`kj < prompt_len`) always visible when `prompt_len > 0`.
        if (kj >= prompt_len and kj < win_start) continue;

        const k_base: usize = batch_kv_base + @as(usize, kj) * kv_stride;
        var dot: f32 = 0.0;
        inline for (0..4) |r| {
            const d: u32 = lane + @as(u32, @intCast(r)) * 32;
            if (d < head_dim) dot = @mulAdd(f32, q_reg[r], k_cache[k_base + d], dot);
        }
        var score = warpSum(dot) * scale;
        if (kj < prompt_len) score += prompt_bias;

        const m_new = @max(m_max, score);
        const alpha = fastExp(m_max - m_new);
        const p = fastExp(score - m_new);
        l_sum = @mulAdd(f32, l_sum, alpha, p);
        m_max = m_new;

        inline for (0..4) |r| {
            const d: u32 = lane + @as(u32, @intCast(r)) * 32;
            if (d < head_dim) acc[r] = @mulAdd(f32, acc[r], alpha, p * v_cache[k_base + d]);
        }
    }

    // Store per-warp partial online softmax state and merge across all 4 warps.
    if (lane == 0) {
        gqa_m[warp] = m_max;
        gqa_l[warp] = l_sum;
    }
    inline for (0..4) |r| {
        const d: u32 = lane + @as(u32, @intCast(r)) * 32;
        if (d < head_dim) gqa_o[@as(usize, warp) * 128 + d] = acc[r];
    }
    barSync();

    if (tid < head_dim) {
        const gm = @max(@max(gqa_m[0], gqa_m[1]), @max(gqa_m[2], gqa_m[3]));
        var total_l: f32 = 0.0;
        var total_o: f32 = 0.0;
        inline for (0..4) |w_idx| {
            const wl_val = gqa_l[w_idx];
            if (wl_val > 0.0) {
                const factor = fastExp(gqa_m[w_idx] - gm);
                total_l = @mulAdd(f32, wl_val, factor, total_l);
                total_o = @mulAdd(f32, gqa_o[w_idx * 128 + tid], factor, total_o);
            }
        }
        out[q_base + tid] = if (total_l > 0.0) total_o / total_l else 0.0;
    }
}

// ============================================================================
// 7. Linear Projections (Q8_0, BF16, F32, Split-Q8 MoG) + Gated Activations
// ============================================================================

/// GGML `Q8_0` linear projection (fast unrolled `m_rows == 2` CFG decode path + 8-row prefill tile):
/// `y[row, col] = dot(x[row], w[col]) + bias[col]`.
/// Grid: ((n_cols + 3) / 4, (m_rows + 7) / 8, 1), Block: (128, 1, 1).
export fn ttsMatmulQ80(
    x: [*]const f32,
    w: [*]const u8,
    bias: [*]const f32,
    y: [*]f32,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    has_bias: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    const col: u32 = @workGroupId(0) * 4 + warp;
    const row_base: u32 = @workGroupId(1) * 8;
    if (col >= n_cols or row_base >= m_rows) return;

    const tile_rows: u32 = @min(8, m_rows - row_base);
    const n_blocks: u32 = k_dim >> 5;
    const row_bytes: usize = @as(usize, n_blocks) * 34;
    const w_row = w + @as(usize, col) * row_bytes;
    const b = if (has_bias != 0) bias[col] else 0.0;

    // Hot CFG decode path (`m_rows == 2` -> `tile_rows == 2`): zero inner-loop branches!
    if (tile_rows == 2) {
        const x0 = x + @as(usize, row_base) * @as(usize, k_dim);
        const x1 = x0 + @as(usize, k_dim);
        var a0: f32 = 0.0;
        var a1: f32 = 0.0;
        var blk: u32 = 0;
        while (blk < n_blocks) : (blk += 1) {
            const b_ptr = w_row + @as(usize, blk) * 34;
            const d_scale = f16ToF32(readU16Le(b_ptr, 0));
            const q_val: i8 = @bitCast(b_ptr[2 + lane]);
            const w_val = @as(f32, @floatFromInt(q_val)) * d_scale;
            const x_col: usize = @as(usize, blk) * 32 + lane;
            a0 = @mulAdd(f32, x0[x_col], w_val, a0);
            a1 = @mulAdd(f32, x1[x_col], w_val, a1);
        }
        const s0 = warpSum(a0);
        const s1 = warpSum(a1);
        if (lane == 0) {
            y[@as(usize, row_base) * @as(usize, n_cols) + col] = s0 + b;
            y[@as(usize, row_base + 1) * @as(usize, n_cols) + col] = s1 + b;
        }
        return;
    }

    var acc: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var blk: u32 = 0;
    while (blk < n_blocks) : (blk += 1) {
        const b_ptr = w_row + @as(usize, blk) * 34;
        const d_scale = f16ToF32(readU16Le(b_ptr, 0));
        const q_val: i8 = @bitCast(b_ptr[2 + lane]);
        const w_val = @as(f32, @floatFromInt(q_val)) * d_scale;
        const x_col: usize = @as(usize, blk) * 32 + lane;
        inline for (0..8) |r| {
            if (r < tile_rows) {
                const xr = x + @as(usize, row_base + @as(u32, @intCast(r))) * @as(usize, k_dim);
                acc[r] = @mulAdd(f32, xr[x_col], w_val, acc[r]);
            }
        }
    }

    inline for (0..8) |r| {
        if (r < tile_rows) {
            const sum = warpSum(acc[r]);
            if (lane == 0) {
                y[@as(usize, row_base + @as(u32, @intCast(r))) * @as(usize, n_cols) + col] = sum + b;
            }
        }
    }
}

/// BF16 linear projection (8-row tiled per weight load):
/// `w` is `[n_cols, k_dim]` when `trans == 0`, or `[k_dim, n_cols]` when `trans != 0`.
/// Grid: ((n_cols + 3) / 4, (m_rows + 7) / 8, 1), Block: (128, 1, 1).
export fn ttsMatmulBf16(
    x: [*]const f32,
    w: [*]const u16,
    bias: [*]const f32,
    y: [*]f32,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    has_bias: u32,
    trans: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    const col: u32 = @workGroupId(0) * 4 + warp;
    const row_base: u32 = @workGroupId(1) * 8;
    if (col >= n_cols or row_base >= m_rows) return;

    const tile_rows: u32 = @min(8, m_rows - row_base);
    var acc: [8]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var k: u32 = lane;
    if (trans == 0) {
        const w_row = w + @as(usize, col) * @as(usize, k_dim);
        while (k < k_dim) : (k += 32) {
            const w_val = bf16ToF32(w_row[k]);
            inline for (0..8) |r| {
                if (r < tile_rows) {
                    const xr = x + @as(usize, row_base + @as(u32, @intCast(r))) * @as(usize, k_dim);
                    acc[r] = @mulAdd(f32, xr[k], w_val, acc[r]);
                }
            }
        }
    } else {
        while (k < k_dim) : (k += 32) {
            const w_val = bf16ToF32(w[@as(usize, k) * @as(usize, n_cols) + col]);
            inline for (0..8) |r| {
                if (r < tile_rows) {
                    const xr = x + @as(usize, row_base + @as(u32, @intCast(r))) * @as(usize, k_dim);
                    acc[r] = @mulAdd(f32, xr[k], w_val, acc[r]);
                }
            }
        }
    }

    const b = if (has_bias != 0) bias[col] else 0.0;
    inline for (0..8) |r| {
        if (r < tile_rows) {
            const sum = warpSum(acc[r]);
            if (lane == 0) {
                y[@as(usize, row_base + @as(u32, @intCast(r))) * @as(usize, n_cols) + col] = sum + b;
            }
        }
    }
}

/// F32 linear projection: `y[row, col] = dot(x[row], w[col]) + bias[col]`.
/// Grid: ((n_cols + 3) / 4, m_rows, 1), Block: (128, 1, 1).
export fn ttsMatmulF32(
    x: [*]const f32,
    w: [*]const f32,
    bias: [*]const f32,
    y: [*]f32,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    has_bias: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    const col: u32 = @workGroupId(0) * 4 + warp;
    const row: u32 = @workGroupId(1);
    if (col >= n_cols or row >= m_rows) return;

    const w_row = w + @as(usize, col) * @as(usize, k_dim);
    const x_row = x + @as(usize, row) * @as(usize, k_dim);
    var acc: f32 = 0.0;
    var k: u32 = lane;
    while (k < k_dim) : (k += 32) {
        acc = @mulAdd(f32, x_row[k], w_row[k], acc);
    }

    const sum = warpSum(acc);
    if (lane == 0) {
        const b = if (has_bias != 0) bias[col] else 0.0;
        y[@as(usize, row) * @as(usize, n_cols) + col] = sum + b;
    }
}

/// Split Q8 projection for VoXtream3 MoG tables (`proj_mus_q8`, `low_mat_q8`):
/// `vals`: `[n_cols, k_dim / 32, 32]` i8, `scales`: `[n_cols, k_dim / 32]` f16.
/// Grid: ((n_cols + 3) / 4, 1, 1), Block: (128, 1, 1).
export fn ttsMatmulSplitQ8(
    x: [*]const f32,
    vals: [*]const i8,
    scales: [*]const u16,
    y: [*]f32,
    n_cols: u32,
    k_dim: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const tid: u32 = @workItemId(0);
    const lane: u32 = tid & 31;
    const warp: u32 = tid >> 5;
    const col: u32 = @workGroupId(0) * 4 + warp;
    if (col >= n_cols) return;

    const n_blocks: u32 = k_dim >> 5;
    const val_row = vals + @as(usize, col) * @as(usize, k_dim);
    const scale_row = scales + @as(usize, col) * @as(usize, n_blocks);

    var acc: f32 = 0.0;
    var blk: u32 = 0;
    while (blk < n_blocks) : (blk += 1) {
        const s = f16ToF32(scale_row[blk]);
        const q = @as(f32, @floatFromInt(val_row[@as(usize, blk) * 32 + lane]));
        acc = @mulAdd(f32, x[@as(usize, blk) * 32 + lane] * q, s, acc);
    }
    const sum = warpSum(acc);
    if (lane == 0) y[col] = sum;
}

export fn ttsGatedAct(
    gate: [*]const f32,
    up: [*]const f32,
    out: [*]f32,
    n_elems: u32,
    use_gelu: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (gid >= n_elems) return;
    const g = gate[gid];
    const act = if (use_gelu != 0) geluTanh(g) else silu(g);
    out[gid] = act * up[gid];
}

/// Out-of-place 2D matrix transpose: `inp[rows, cols]` -> `out[cols, rows]`.
/// Grid: ((rows * cols + 255) / 256, 1, 1), Block: (256, 1, 1).
export fn ttsTranspose2d(
    inp: [*]const f32,
    out: [*]f32,
    rows: u32,
    cols: u32,
) callconv(.kernel) void {
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    const total: u32 = rows * cols;
    if (gid >= total) return;
    const r: u32 = gid / cols;
    const c: u32 = gid % cols;
    out[@as(usize, c) * @as(usize, rows) + r] = inp[gid];
}
