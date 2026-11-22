//! neutrino: an LLM inference engine built around fused kernels and a
//! persistent megakernel. Library surface; see `docs/design/architecture.md`.

/// Quantisation formats.
pub const quant = @import("quant");
/// Model description format.
pub const model = @import("model");
/// Block kinds.
pub const blocks = @import("blocks");
/// Model descriptions.
pub const models = @import("models");
/// Weights files.
pub const weights = @import("weights");
/// CUDA Driver API bindings.
pub const cuda = @import("cuda");
