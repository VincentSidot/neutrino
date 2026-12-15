//! Shared NVPTX (`sm_86`) device primitives for auxiliary GPU engines
//! (`vision`, `audio/stt`, `audio/tts`, `audio/jev`, `image_gen`, `#90`).
//!
//! Deliberately kept separate from `src/blocks/{qwen4,inkling}/` so hand-tuned
//! LLM decode/prefill SASS remains 100 % untouched (`tools/ptx_same.py`).

/// CTA-wide barrier with full memory clobber (`bar.sync 0`).
pub inline fn barSync() void {
    asm volatile ("bar.sync 0;" ::: .{ .memory = true });
}

/// Warp-wide barrier with full memory clobber (`bar.warp.sync 0xffffffff`).
pub inline fn barWarpSync() void {
    asm volatile ("bar.warp.sync 0xffffffff;" ::: .{ .memory = true });
}

/// Converts raw IEEE-754 BF16 bits to F32.
pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Rounds F32 to BF16 bits via hardware `cvt.rn.bf16.f32` (`sm_86`).
pub inline fn f32ToBf16(x: f32) u16 {
    var out: u16 = undefined;
    asm volatile ("cvt.rn.bf16.f32 %[out], %[in];"
        : [out] "=h" (out),
        : [in] "f" (x),
    );
    return out;
}

/// Converts raw IEEE-754 F16 bits to F32.
pub inline fn f16ToF32(bits: u16) f32 {
    return @as(f32, @as(f16, @bitCast(bits)));
}

/// Packs two F32 values `(lo, hi)` into one packed `bf16x2` (`cvt.rn.bf16x2.f32`).
pub inline fn f32x2ToBf16x2(lo: f32, hi: f32) u32 {
    return asm volatile ("cvt.rn.bf16x2.f32 %[out], %[hi], %[lo];"
        : [out] "=r" (-> u32),
        : [hi] "f" (hi),
          [lo] "f" (lo),
    );
}

/// BF16 Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` accumulate.
pub inline fn hmma16816Bf16Acc(acc: *[4]f32, a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32) void {
    var d0 = acc[0];
    var d1 = acc[1];
    var d2 = acc[2];
    var d3 = acc[3];
    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 " ++
            "{%[d0], %[d1], %[d2], %[d3]}, " ++
            "{%[a0], %[a1], %[a2], %[a3]}, " ++
            "{%[b0], %[b1]}, " ++
            "{%[c0], %[c1], %[c2], %[c3]};"
        : [d0] "=f" (d0),
          [d1] "=f" (d1),
          [d2] "=f" (d2),
          [d3] "=f" (d3),
        : [a0] "r" (a0),
          [a1] "r" (a1),
          [a2] "r" (a2),
          [a3] "r" (a3),
          [b0] "r" (b0),
          [b1] "r" (b1),
          [c0] "f" (d0),
          [c1] "f" (d1),
          [c2] "f" (d2),
          [c3] "f" (d3),
    );
    acc[0] = d0;
    acc[1] = d1;
    acc[2] = d2;
    acc[3] = d3;
}

/// Warp butterfly shuffle on `f32` (`shfl.sync.bfly.b32`).
pub inline fn shflBflyF32(val: f32, mask: u32) f32 {
    const bits: u32 = @bitCast(val);
    const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (bits),
          [mask] "r" (mask),
    );
    return @bitCast(other);
}

/// Warp butterfly shuffle on `i32` (`shfl.sync.bfly.b32`).
pub inline fn shflBflyI32(val: i32, mask: u32) i32 {
    const bits: u32 = @bitCast(val);
    const other = asm volatile ("shfl.sync.bfly.b32 %[out], %[in], %[mask], 0x1f, 0xffffffff;"
        : [out] "=r" (-> u32),
        : [in] "r" (bits),
          [mask] "r" (mask),
    );
    return @bitCast(other);
}

/// Warp-wide butterfly sum reduction over all 32 lanes.
pub inline fn warpSum(val: f32) f32 {
    var acc = val;
    comptime var step: u32 = 1;
    inline while (step < 32) : (step *= 2) {
        acc += shflBflyF32(acc, step);
    }
    return acc;
}

/// Warp-wide butterfly max reduction over all 32 lanes.
pub inline fn warpMax(val: f32) f32 {
    var acc = val;
    comptime var step: u32 = 1;
    inline while (step < 32) : (step *= 2) {
        acc = @max(acc, shflBflyF32(acc, step));
    }
    return acc;
}

/// Fast SFU `2^x` (`ex2.approx.ftz.f32`).
pub inline fn fastExp2(x: f32) f32 {
    return asm volatile ("ex2.approx.ftz.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

/// Fast SFU `log2(x)` (`lg2.approx.f32`).
pub inline fn fastLog2(x: f32) f32 {
    return asm volatile ("lg2.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

/// Fast SFU `exp(x)` via `ex2.approx.ftz.f32`.
pub inline fn fastExp(x: f32) f32 {
    const log2e: f32 = 1.4426950408889634;
    return fastExp2(x * log2e);
}

/// Fast SFU `ln(x)` via `lg2.approx.ftz.f32`.
pub inline fn fastLog(x: f32) f32 {
    const lg2 = asm volatile ("lg2.approx.ftz.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
    return lg2 * 0.6931471805599453;
}

/// Fast SFU `log10(x)` via `lg2.approx.ftz.f32`.
pub inline fn fastLog10(x: f32) f32 {
    const lg2 = asm volatile ("lg2.approx.ftz.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
    return lg2 * 0.3010299956639812;
}

/// Fast SFU `1 / sqrt(x)` (`rsqrt.approx.f32`).
pub inline fn fastRsqrt(x: f32) f32 {
    return asm volatile ("rsqrt.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

/// Fast SFU `sin(x)` (`sin.approx.f32`).
pub inline fn fastSin(x: f32) f32 {
    return asm volatile ("sin.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

/// Fast SFU `cos(x)` (`cos.approx.f32`).
pub inline fn fastCos(x: f32) f32 {
    return asm volatile ("cos.approx.f32 %[out], %[in];"
        : [out] "=f" (-> f32),
        : [in] "f" (x),
    );
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))`.
pub inline fn sigmoid(x: f32) f32 {
    if (x >= 0.0) return 1.0 / (1.0 + fastExp(-x));
    const e = fastExp(x);
    return e / (1.0 + e);
}

/// Numerically stable SiLU `x * sigmoid(x)`.
pub inline fn silu(x: f32) f32 {
    if (x >= 0.0) return x / (1.0 + fastExp(-x));
    const e = fastExp(x);
    return (x * e) / (1.0 + e);
}

/// Numerically stable softplus `ln(1 + exp(x))`.
pub inline fn softplus(x: f32) f32 {
    if (x > 20.0) return x;
    return fastLog(1.0 + fastExp(x));
}

/// Tanh-approximated GELU matching `ggml_gelu` / PyTorch `approximate="tanh"`.
pub inline fn geluTanh(x: f32) f32 {
    const c_sqrt_2_over_pi: f32 = 0.7978845608028654;
    const inner = c_sqrt_2_over_pi * (x + 0.044715 * x * x * x);
    const az = @abs(inner);
    const e = if (az > 10.0) @as(f32, 0.0) else fastExp(-2.0 * az);
    const t = (1.0 - e) / (1.0 + e);
    const th = if (inner < 0.0) -t else t;
    return 0.5 * x * (1.0 + th);
}

/// Exact `F.gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))` via Abramowitz-Stegun 7.1.26 (`< 1.5e-7`).
pub inline fn geluErf(x: f32) f32 {
    const z = x * 0.7071067811865475;
    const az = @abs(z);
    const t = 1.0 / (1.0 + 0.3275911 * az);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const e = if (az > 6.0) @as(f32, 0.0) else fastExp(-az * az);
    const erf_abs = 1.0 - poly * e;
    const erf_z = if (z >= 0.0) erf_abs else -erf_abs;
    return 0.5 * x * (1.0 + erf_z);
}
