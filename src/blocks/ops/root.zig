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

test {
    _ = rope;
    _ = attn;
    _ = moe;
    _ = gdn;
}
