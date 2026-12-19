//! Reusable model-agnostic GPU & CPU building blocks (`#31`).
//!
//! New model families (e.g. Llama-3, Qwen3 dense, Mistral, Gemma, DeepSeek)
//! assemble their blocks from these comptime-specialized primitives without
//! duplicating RoPE, paged KV-cache, MoE indirection, or GDN math.

/// Standard, NeoX, and IMRoPE rotary positional embedding helpers.
pub const rope = @import("rope.zig");
/// Paged & contiguous KV-cache addressing, `Q8_0`/`SealKV Q4_1`, and online softmax.
pub const attn = @import("attn.zig");
/// MoE expert row indirection (`elastic_vram`), routing telemetry, and Top-K softmax.
pub const moe = @import("moe.zig");
/// Gated DeltaNet activations, exponential decay, and delta-rule state updates.
pub const gdn = @import("gdn.zig");
/// Comptime-parameterized `sm_86` `IMMA.16832` INT8 Tensor Core GEMM tiles (`Q8_0`, `MXFP4`).
pub const imma_gemm = @import("imma_gemm.zig");
/// `RHT256`/`RHT128` FWHT, `SealKV` (`Q4_1 + Sink16`) & `Q8_0` KV compaction, and Split-K FlashDecoding.
pub const kv_compact = @import("kv_compact.zig");
/// Parameterized 3-stage multi-CTA IEEE-754 radix top-K + deterministic tie-break + Bitonic sort.
pub const sparse_topk = @import("sparse_topk.zig");
/// Reusable two-stage vocabulary argmax returning `(top1_id, top1_val, margin = top1 - top2)`.
pub const reduce_argmax = @import("reduce_argmax.zig");
/// Reusable RMSNorm, QK-RMSNorm + split-half 1D RoPE, and 256-thread CTA reductions.
pub const norm = @import("norm.zig");
/// Reusable elementwise SwiGLU, residual add, and block-32 dynamic `Q8_0` quantization.
pub const elem = @import("elem.zig");

test {
    _ = rope;
    _ = attn;
    _ = moe;
    _ = gdn;
    _ = imma_gemm;
    _ = kv_compact;
    _ = sparse_topk;
    _ = reduce_argmax;
    _ = norm;
    _ = elem;
}
