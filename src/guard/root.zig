//! Pure-Zig CPU indirect prompt-injection scanner (`DebertaV2ForSequenceClassification`,
//! `0 MiB` GPU VRAM, compatible with ProtectAI v2 & Meta Prompt Guard 2, `#142`).

/// Pure-Zig SentencePiece Unigram tokenizer (`tokenizer.json`).
pub const unigram = @import("unigram.zig");
/// Multithreaded SIMD CPU DeBERTa-v2/v3 sequence classifier (`0 MiB` VRAM).
pub const deberta_cpu = @import("deberta_cpu.zig");

/// Primary DeBERTa prompt-injection guard handle.
pub const DebertaGuard = deberta_cpu.DebertaGuard;
/// Prompt-injection scan verdict & score.
pub const ScanResult = deberta_cpu.ScanResult;

test {
    _ = unigram;
    _ = deberta_cpu;
}
