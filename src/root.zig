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
/// Runtime contract between host and kernels.
pub const runtime = @import("runtime");
/// Host side of a decode.
pub const engine = @import("engine");
/// Machine measurements.
pub const bench = @import("bench");
/// Validation against reference dumps.
pub const validate = @import("validate");
/// PTX of every kernel of the binary, NUL-terminated.
pub const kernels_ptx: [:0]const u8 = @embedFile("kernels_ptx");
