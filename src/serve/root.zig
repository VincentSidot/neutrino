//! Serving layer for neutrino: token sampling, stateful Qwen4+MTP inference
//! sessions, and (next) the OpenAI-compatible HTTP/SSE server.

/// Token sampling (greedy, top-k/top-p, exact speculative rejection).
pub const sampler = @import("sampler.zig");
/// Stateful Qwen4-35B-A3B + native MTP (`blk.40`) streaming session.
pub const session = @import("session.zig");

test {
    _ = sampler;
    _ = session;
}
