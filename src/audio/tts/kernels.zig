//! Pure-Zig NVPTX (`sm_86`) GPU kernels for **VoXtream3 + Mimi Codec** (`#74`).
//!
//! Strictly compiled only when `-Denable-tts=true` (e.g. `profiles/voice-1m.zon`)
//! so text-only `neutrino-serve` builds compile zero TTS PTX/CUBINs.
//!
//! Exported kernels:
//! - `ttsCausalConv1d`: Causal dilated/grouped Conv1D + bias (Mimi SEANet encoder/decoder).
//! - `ttsCausalConvTranspose1d`: Causal ConvTranspose1D upsampling (`8x/6x/5x/4x -> 24 kHz`).
//! - `ttsElu`: Elementwise ELU (`x >= 0 ? x : exp(x) - 1`).
//! - `ttsLayerNorm`: Standard LayerNorm with weight + bias (`mimi_decoder_transformer`).
//! - `ttsRmsNorm`: RMSNorm with optional Gemma2 `(1 + w)` unit-offset mode (`temp_former`, `dep_former`, `mog_head`).
//! - `ttsRopeStep`: Single-step 1D RoPE using precomputed `rope_freqs` (`temp_former`/`dep_former`) or `theta`.
//! - `ttsGqaStep`: Single-step causal/sliding-window GQA attention (`16Q/4KV`, `8Q/2KV`, `9Q/9KV`).
//! - `ttsMatmulQ80`: Raw GGML `Q8_0` linear projection (`Y = X @ W_q8_0^T + bias`).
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

// ============================================================================
// 1. Causal Conv1D (with dilation & groups) + bias — Mimi SEANet blocks
// ============================================================================
//
// `inp`:  [C_in, T_in] f32 (includes causal left-context history of `(K-1)*dilation` frames)
// `w`:    [C_out, C_in/groups, K] f32
// `bias`: [C_out] f32 (`has_bias != 0`)
// `out`:  [C_out, T_out] f32
// Grid: ((C_out * T_out + 255) / 256, 1, 1), Block: (256, 1, 1).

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

    const ot: u32 = gid % t_out;
    const oc: u32 = gid / t_out;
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
    out[gid] = acc;
}

// ============================================================================
// 2. Causal ConvTranspose1D + bias — Mimi SEANet 1920x waveform upsampler
// ============================================================================
//
// `inp`:  [C_in, T_in] f32
// `w`:    [C_in, C_out, K] f32 (PyTorch ConvTranspose1d layout)
// `bias`: [C_out] f32 (`has_bias != 0`)
// `out`:  [C_out, T_out] f32 (`T_out = T_in * stride`)
// Grid: ((C_out * T_out + 255) / 256, 1, 1), Block: (256, 1, 1).

export fn ttsCausalConvTranspose1d(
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
    trim_right: u32,
    has_bias: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    const total: u32 = c_out * t_out;
    if (gid >= total) return;

    const ot: u32 = gid % t_out;
    const oc: u32 = gid / t_out;
    const full_t: u32 = ot + trim_right;

    var acc: f32 = if (has_bias != 0) bias[oc] else 0.0;
    const k_start: u32 = full_t % stride;

    var ic: u32 = 0;
    while (ic < c_in) : (ic += 1) {
        const in_base: usize = @as(usize, ic) * @as(usize, t_in);
        const w_base: usize = (@as(usize, ic) * @as(usize, c_out) + oc) * @as(usize, k_size);
        var k: u32 = k_start;
        while (k < k_size) : (k += stride) {
            if (full_t < k) break;
            const it: u32 = (full_t - k) / stride;
            if (it < t_in) {
                acc = @mulAdd(f32, inp[in_base + it], w[w_base + k], acc);
            }
        }
    }
    out[gid] = acc;
}

// ============================================================================
// 3. ELU Activation (Mimi SEANet)
// ============================================================================

export fn ttsElu(buf: [*]f32, n_elems: u32) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const gid: u32 = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (gid >= n_elems) return;
    const v = buf[gid];
    if (v < 0.0) buf[gid] = fastExp(v) - 1.0;
}

// ============================================================================
// 4. LayerNorm & RMSNorm (supports Llama, Gemma2 `1+w`, and GPT-NeoX)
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
// 5. Single-step 1D RoPE (Llama-3 `rope_freqs` or standard `theta`)
// ============================================================================
//
// Grid: (n_heads, 1, 1), Block: (64, 1, 1) — supports head_dim <= 128.

export fn ttsRopeStep(
    buf: [*]f32,
    rope_freqs: [*]const f32,
    head_dim: u32,
    pos: u32,
    rope_theta: f32,
    use_freqs_table: u32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h: u32 = @workGroupId(0);
    const d: u32 = @workItemId(0);
    const half: u32 = head_dim >> 1;
    if (d >= half) return;

    const base: usize = @as(usize, h) * @as(usize, head_dim);
    const inv_dim: f32 = -2.0 / @as(f32, @floatFromInt(head_dim));
    const base_freq = fastExp2(@as(f32, @floatFromInt(d)) * inv_dim * fastLog2(rope_theta));
    const freq = if (use_freqs_table != 0) base_freq / rope_freqs[d] else base_freq;
    const angle = @as(f32, @floatFromInt(pos)) * freq;
    const c = fastCos(angle);
    const s = fastSin(angle);
    const x0 = buf[base + d];
    const x1 = buf[base + d + half];
    buf[base + d] = x0 * c - x1 * s;
    buf[base + d + half] = x0 * s + x1 * c;
}

// ============================================================================
// 6. Single-step Causal / Sliding-Window GQA Attention
// ============================================================================
//
// Grid: (n_heads, 1, 1), Block: (32, 1, 1) — 1 warp per head, head_dim <= 128.

export fn ttsGqaStep(
    q: [*]const f32,
    k_cache: [*]const f32,
    v_cache: [*]const f32,
    out: [*]f32,
    kv_len: u32,
    window: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
) callconv(.kernel) void {
    @setFloatMode(.optimized);
    const h: u32 = @workGroupId(0);
    const lane: u32 = @workItemId(0);
    if (h >= n_heads) return;

    const kv_h: u32 = h / (n_heads / n_kv_heads);
    const q_base: usize = @as(usize, h) * @as(usize, head_dim);
    const kv_stride: usize = @as(usize, n_kv_heads) * @as(usize, head_dim);
    const kv_head_off: usize = @as(usize, kv_h) * @as(usize, head_dim);

    var q_reg: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    var acc: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    inline for (0..4) |r| {
        const d: u32 = lane + @as(u32, @intCast(r)) * 32;
        if (d < head_dim) q_reg[r] = q[q_base + d];
    }

    const start_pos: u32 = if (window > 0 and kv_len > window) kv_len - window else 0;
    var m_max: f32 = -1.0e30;
    var l_sum: f32 = 0.0;

    var kj: u32 = start_pos;
    while (kj < kv_len) : (kj += 1) {
        const k_base: usize = @as(usize, kj) * kv_stride + kv_head_off;
        var dot: f32 = 0.0;
        inline for (0..4) |r| {
            const d: u32 = lane + @as(u32, @intCast(r)) * 32;
            if (d < head_dim) dot = @mulAdd(f32, q_reg[r], k_cache[k_base + d], dot);
        }
        const score = warpSum(dot) * scale;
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

    const inv_l = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
    inline for (0..4) |r| {
        const d: u32 = lane + @as(u32, @intCast(r)) * 32;
        if (d < head_dim) out[q_base + d] = acc[r] * inv_l;
    }
}

// ============================================================================
// 7. Raw GGML `Q8_0` Linear Projection + Gated Activations (SwiGLU / GeGLU)
// ============================================================================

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
    const row: u32 = @workGroupId(1);
    if (col >= n_cols or row >= m_rows) return;

    const n_blocks: u32 = k_dim >> 5;
    const row_bytes: usize = @as(usize, n_blocks) * 34;
    const w_row = w + @as(usize, col) * row_bytes;
    const x_row = x + @as(usize, row) * @as(usize, k_dim);

    var acc: f32 = 0.0;
    var blk: u32 = 0;
    while (blk < n_blocks) : (blk += 1) {
        const b_ptr = w_row + @as(usize, blk) * 34;
        const d_scale = f16ToF32(readU16Le(b_ptr, 0));
        const q_val: i8 = @bitCast(b_ptr[2 + lane]);
        acc = @mulAdd(f32, x_row[@as(usize, blk) * 32 + lane] * @as(f32, @floatFromInt(q_val)), d_scale, acc);
    }

    const sum = warpSum(acc);
    if (lane == 0) {
        const b = if (has_bias != 0) bias[col] else 0.0;
        y[@as(usize, row) * @as(usize, n_cols) + col] = sum + b;
    }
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
