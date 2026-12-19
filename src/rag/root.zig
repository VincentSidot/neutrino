//! Native pure-Zig NVPTX local RAG module (`Qwen3-Embedding-0.6B` &
//! `Qwen3-Reranker-0.6B`, `0 MiB` VRAM at rest under `VramArbiter`, `#145`).

/// Pure-Zig NVPTX `Qwen3-0.6B` embedding & cross-encoder reranking engine.
pub const engine = @import("engine.zig");

/// Primary Qwen3 RAG engine handle.
pub const Qwen3RagEngine = engine.Qwen3RagEngine;
/// Embedding batch output.
pub const EmbedResult = engine.EmbedResult;
/// Rerank output.
pub const RerankResult = engine.RerankResult;
/// Scored rerank item.
pub const RerankItem = engine.RerankItem;

test {
    _ = engine;
}
